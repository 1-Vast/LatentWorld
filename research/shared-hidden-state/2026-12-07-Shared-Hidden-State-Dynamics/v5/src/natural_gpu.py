"""GPU comparison on predeclared two-stage natural trajectories."""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn


class Transition(nn.Module):
    def __init__(self, dimension, conditions, rank=0, fixed_operator=False, width=128):
        super().__init__()
        self.rank = rank
        self.fixed_operator = fixed_operator
        if rank:
            self.base = nn.Linear(dimension, dimension)
            self.left = nn.Linear(rank, dimension, bias=False)
            self.right = nn.Linear(dimension, rank, bias=False)
            self.context = nn.Linear(conditions, rank + dimension)
        else:
            self.net = nn.Sequential(nn.Linear(dimension + conditions, width), nn.SiLU(),
                                     nn.Linear(width, dimension))

    def forward(self, state, context):
        if self.rank:
            scale, offset = self.context(context).split((self.rank, state.shape[-1]), dim=-1)
            if self.fixed_operator:
                scale = self.context(torch.full_like(context, 1 / context.shape[-1]))[..., :self.rank]
            return state + self.base(state) + self.left(scale * self.right(state)) + offset
        return state + self.net(torch.cat((state, context), dim=-1))


def training_step(model, other, arm, a, b, c, k1, k2, weight):
    middle = model(a, k1)
    if arm == 'teacher':
        current = b
    elif arm == 'stopped':
        current = middle.detach()
    elif arm == 'mixed':
        current = (b + middle) * .5
    elif arm == 'direct':
        current = a
    else:
        current = middle
    last = other(current, k2)
    return (weight * ((middle - b).square() + (last - c).square()).mean(1)).sum()


def rollout_error(other, middle, measured_middle, end, observed_update, target, context):
    """Exact error decomposition and local norms in the frozen state coordinates."""
    initial = middle - measured_middle
    propagated = end - observed_update
    local = observed_update - target
    error = end - target
    torch.testing.assert_close(error, propagated + local, atol=2e-6, rtol=1e-5)
    jacobian = torch.func.jacrev(other, argnums=0)
    with torch.no_grad():
        matrices = torch.vmap(jacobian)(measured_middle, context)
        spectral = torch.linalg.svdvals(matrices)[..., 0]
    rms = lambda delta: delta.square().mean(1).sqrt()
    return {
        'initial_rms': rms(initial),
        'propagated_rms': rms(propagated),
        'local_rms': rms(local),
        'total_rms': rms(error),
        'cross_term': 2 * (propagated * local).mean(1),
        'local_jacobian_norm': spectral,
    }


def response_batches(cache, axis, seed, steps):
    import pandas as pd
    from e05_response import descriptors, orient, sha256

    with np.load(cache, allow_pickle=False) as archive:
        assert np.array_equal(archive['genes'], axis)
        labels = pd.DataFrame(archive['labels'], columns=archive['fields'])
        labels['source_id'], labels['is_control'] = archive['source_id'], archive['is_control']
        values = archive['mean']
        observed = archive['observed']
    eligible = labels.source_id.ge(0)
    train = labels.loc[eligible & ~labels.is_control & labels.replicate.eq('rep2')]
    controls = labels.loc[eligible & labels.is_control & labels.replicate.eq('rep2')]
    control_map = {int(k): group.sort_values('well').index.to_numpy()
                   for k, group in controls.groupby('source_id')}
    assert len(train) == 2444 and len(controls) == 52
    assert all(len(indices) == 2 for indices in control_map.values())
    target, source, reference = orient(train, control_map)
    assert np.all(source != reference)
    context, _ = descriptors(labels, target, target)
    rng = np.random.default_rng(seed + 50000)
    picks = rng.integers(len(target), size=(steps, 128))
    return values[source], values[target], values[target] - values[reference], context, observed, picks, {
        'train_wells': len(train), 'input_reference_wells': len(controls),
        'unique_sampled_treatment_wells': int(np.unique(target[picks]).size),
        'presentations': int(picks.size), 'source_sha256': sha256(cache),
    }


def adapt_encoder(parent, bags, anchors, source_ids, target_ids, context, seed, steps,
                  response_cache=None, axis=None, schedule=None):
    """Adapt on selected D2 edges while preserving the original state coordinates."""
    encoder = copy.deepcopy(parent).train()
    rng = np.random.default_rng(seed)
    device = context.device
    targets = torch.as_tensor(np.stack([anchors[pid] for pid in target_ids]),
                              dtype=torch.float32, device=device)
    originals = torch.as_tensor(np.stack([anchors[pid] for pid in source_ids]),
                                dtype=torch.float32, device=device)
    scale = originals.std(0, unbiased=False).clamp_min(.1)
    torch.manual_seed(seed)
    transition = Transition(targets.shape[1], context.shape[1]).to(device)
    groups = [
        {'params': encoder.parameters(), 'lr': 1e-4},
        {'params': transition.parameters(), 'lr': .002},
    ]
    order = [('D2', step) for step in range(steps)]
    exposure = {}
    if schedule:
        from e05_response import ConditionalModel
        x, y, delta, metadata, mask, picks, exposure = response_batches(response_cache, axis, seed, steps)
        x, y, delta, metadata, mask = [torch.as_tensor(v, device=device) for v in (x, y, delta, metadata, mask)]
        config = dict(genes=x.shape[1], width=encoder.project.out_features,
                      latent=targets.shape[1], depth=len(encoder.blocks) - 1, mode=encoder.mode)
        response = ConditionalModel(config, metadata.shape[1]).to(device)
        groups.extend([{'params': response.condition.parameters(), 'lr': .002},
                       {'params': response.readout.parameters(), 'lr': .002}])
        response_order = [('D1', step) for step in range(steps)]
        order = (response_order + order if schedule == 'sequential'
                 else [item for pair in zip(response_order, order) for item in pair])
    optimizer = torch.optim.AdamW(groups)
    curve = []
    d2_seen = set()
    for task, index in order:
        if task == 'D1':
            pick = picks[index]
            encoded = encoder.encode(x[pick], mask.expand_as(x[pick]))
            predicted_delta = response.predict(encoded, metadata[pick])
            loss = ((predicted_delta - delta[pick]).square()[:, mask].mean()
                    + (predicted_delta + x[pick] - y[pick]).square()[:, mask].mean()) * .5
            anchor = None
        else:
            pick = rng.choice(len(source_ids), min(8, len(source_ids)), replace=False)
            d2_seen.update(int(i) for i in pick)
            encoded = torch.stack([encoder.encode(*bags[source_ids[i]]).mean(0) for i in pick])
            loss = ((transition(encoded, context[pick]) - targets[pick]) / scale).square().mean()
            anchor = ((encoded - originals[pick]) / scale).square().mean()
        optimizer.zero_grad(set_to_none=True)
        (loss if anchor is None else loss + .25 * anchor).backward()
        grad = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 5.).item()
        if not np.isfinite(grad):
            raise FloatingPointError('nonfinite encoder gradient')
        optimizer.step()
        step = index + 1
        if step in (1, steps) or step % 50 == 0:
            curve.append(dict(step=step, task=task, loss=loss.item(),
                              anchor=None if anchor is None else anchor.item(), grad=grad))
    exposure['unique_d2_edges'] = len({(source_ids[i], target_ids[i]) for i in d2_seen})
    return encoder.eval(), curve, exposure


def run(args):
    sys.path[:0] = [str(args.prior / 'code'), str(args.state / 'code')]
    import probe
    from matched_rollout import strict_rows, row_groups, common_by_context

    started = time.monotonic()
    device = torch.device('cuda')
    torch.set_num_threads(2)
    evidence = args.prior / 'evidence'
    manifest_path = evidence / 'split_manifest.json'
    digest = probe.digest(manifest_path)
    assert digest == '334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17'
    manifest, _, _, clouds, masks = probe.load(manifest_path, True)
    lookup = {r['edge_index']: r for r in manifest['edges']}
    prev = {(r['role'], r['trajectory_id'], r['target_id']): r for r in lookup.values()}
    with np.load(evidence / 'development-final/predictions.npz') as dev, \
         np.load(evidence / 'historical-7/predictions.npz') as hist:
        take = strict_rows(dev, hist)
        rows = [lookup[int(hist['edge'][i])] for i in take]
        observed = hist['mask'][take]
        swaps = [[lookup[int(hist['edge'][i])]['source_id'] for i in draw]
                 for draw in hist['current_swap'][:, take]]
    first = [prev[r['role'], r['trajectory_id'], r['source_id']] for r in rows]
    ids = [[r['source_id'] for r in first], [r['source_id'] for r in rows],
           [r['target_id'] for r in rows]]
    fit = np.array([r['role'] == 'fit' for r in rows])
    groups = row_groups(rows)
    schedule_keys = [(probe.time_key(i), probe.time_key(j)) for i, j in zip(first, rows)]
    unique = sorted(set(k for k, use in zip(schedule_keys, fit) if use))
    schedule = np.array([[k == v for v in unique] for k in schedule_keys], dtype=float)
    assert np.all(schedule.sum(1) == 1)
    selected_ids = sorted(set(sum(ids, []) + sum(swaps, [])))
    first_bag = {pid: clouds[pid][::2] for pid in selected_ids}
    second = {pid: clouds[pid][1::2] for pid in selected_ids}
    assert min(map(len, second.values())) > 0
    means = {pid: first_bag[pid].mean(0, dtype=float) for pid in selected_ids}
    y = np.stack([clouds[pid].mean(0, dtype=float) for pid in ids[2]])
    measured_middle = np.stack([second[pid].mean(0, dtype=float) for pid in ids[1]])
    dy = y - measured_middle
    if args.axis:
        import importlib
        sys.path.insert(0, str(args.model_dir))
        module = importlib.import_module('e04_model')
        with np.load(Path(manifest['source']) / 'edges.npz', allow_pickle=False) as archive:
            gene_index = {g: i for i, g in enumerate(archive['feature_names'].tolist())}
        with args.axis.open(encoding='utf-8') as stream:
            axis = [r['ensembl'] for r in csv.DictReader(stream, delimiter='\t')]
        ix = np.array([gene_index[z] for z in axis])
        transfer_mask = np.ones(len(ix), dtype=bool)
        if args.mask_coverage_npz:
            with np.load(args.mask_coverage_npz, allow_pickle=False) as mask_archive:
                coverage = mask_archive['observed']
                assert np.array_equal(mask_archive['genes'], axis)
            transfer_mask = coverage.reshape(-1, len(ix)).any(0)
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        config = {k: saved['config'][k] for k in ('genes', 'width', 'latent', 'depth', 'mode')}
        torch.manual_seed(7)
        encoder = module.MaskedCellEncoder(**config).to(device).eval()
        if args.representation == 'inherit':
            encoder.load_state_dict(saved['model'])
        else:
            for key in ('mean', 'scale'):
                getattr(encoder, key).copy_(saved['model'][key])
        bags = {}
        for pid in selected_ids:
            x = torch.tensor(first_bag[pid][:, ix], device=device)
            mask = torch.tensor(masks[pid][ix] & transfer_mask, device=device).expand_as(x)
            bags[pid] = (x, mask)

        @torch.no_grad()
        def population_vectors(model):
            return {pid: model.encode(*bag).mean(0).cpu().numpy().astype(float)
                    for pid, bag in bags.items()}

        means = population_vectors(encoder)
    feature_means = means
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    k1 = t(np.column_stack((schedule, np.zeros(len(rows)))))
    k2 = t(np.column_stack((schedule, np.ones(len(rows)))))
    records, curves, diagnostics, adaptation = [], [], [], []
    predictions = {'edge': np.array([r['edge_index'] for r in rows]), 'measured': y,
                   'displacement': dy, 'observe': observed}
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(np.flatnonzero(fit & col.astype(bool))) for col in schedule.T]
        for fraction in args.fractions:
            ix = np.sort(np.concatenate([z[:max(1, int(np.ceil(fraction * len(z))))] for z in orders]))
            use = np.isin(np.arange(len(rows)), ix)
            training_ids = sorted({pid for leg in ids for j, pid in enumerate(leg) if use[j]})
            values = feature_means
            if args.adapt_steps:
                source_ids = [leg[i] for leg in ids[:2] for i in ix]
                target_ids = [leg[i] for leg in ids[1:] for i in ix]
                tuned, trace, exposure = adapt_encoder(
                    encoder, bags, feature_means, source_ids, target_ids, torch.cat((k1[ix], k2[ix])),
                    seed, args.adapt_steps, args.mask_coverage_npz, axis, args.joint_schedule)
                values = population_vectors(tuned)
                adaptation.append(dict(seed=seed, fraction=fraction, train_windows=len(ix), curve=trace,
                                       schedule=args.joint_schedule, exposure=exposure,
                                       train_edge_presentations=args.adapt_steps * min(8, len(source_ids)),
                                       heldout_encoder_shift_rms=float(np.mean([
                                           np.mean((values[pid] - feature_means[pid]) ** 2)
                                           for pid in set(selected_ids) - set(training_ids)]) ** .5)))
                torch.save({'config': config, 'model': tuned.state_dict()},
                           args.out / f'{seed}-{fraction}-encoder.pt')
            train_values = np.stack([values[pid] for pid in training_ids])
            center = train_values.mean(0)
            means = {pid: vector - center for pid, vector in values.items()}
            if args.representation == 'pca':
                _, singular, basis = np.linalg.svd(train_values - center, full_matrices=False)
                rank = min(64, int((singular > singular[0] * 1e-8).sum()))
                if rank < 1:
                    raise ValueError('PCA needs at least one resolved training direction')
                means = {pid: vector @ basis[:rank].T for pid, vector in means.items()}
            scale = np.stack([means[pid] for pid in training_ids]).std(0).clip(min=1e-4)
            means = {pid: vector / scale for pid, vector in means.items()}
            x0, x1, x2 = (np.stack([means[pid] for pid in leg]) for leg in ids)
            a, b, c = map(t, (x0, x1, x2))
            g = groups[use]
            weight = t(probe.weights(g))
            weight = weight / weight.sum()
            if args.rfst:
                x, _, delta, metadata, mask, picks, exposure = response_batches(
                    args.mask_coverage_npz, axis, seed, args.steps)
                with torch.no_grad():
                    inputs = torch.as_tensor(x, device=device)
                    d1_mask = torch.as_tensor(mask, device=device)
                    d1_state = encoder.encode(inputs, d1_mask.expand_as(inputs))
                    d1_state = (d1_state - t(center)) / t(scale)
                d1_delta, d1_metadata = t(delta), t(metadata)
                picks = torch.as_tensor(picks, device=device)
                adaptation.append(dict(seed=seed, fraction=fraction, exposure=exposure))
            for arm in args.arms:
                torch.manual_seed(seed)
                fixed_operator = arm.endswith('_fixed')
                rank = 8 if args.rfst else 0
                if arm.startswith('rank'):
                    rank = int(arm.removeprefix('rank').removesuffix('_fixed'))
                width = int(arm.removeprefix('mlp')) if arm.startswith('mlp') else 128
                model = Transition(a.shape[1], k1.shape[1], rank, fixed_operator, width).to(device)
                other = Transition(a.shape[1], k1.shape[1]).to(device) if arm == 'independent' else model
                parameters = list(model.parameters())
                if other is not model:
                    parameters.extend(other.parameters())
                optimizer = torch.optim.AdamW(parameters, lr=.002, weight_decay=.01)
                if args.rfst and arm != 'd2_only':
                    response = Transition(a.shape[1], d1_metadata.shape[1], rank).to(device)
                    response.left.load_state_dict(model.left.state_dict())
                    response.right.load_state_dict(model.right.state_dict())
                    if arm == 'shared_basis':
                        response.left, response.right = model.left, model.right
                    head = nn.Linear(a.shape[1], len(axis)).to(device)
                    d1_parameters = list(response.parameters()) + list(head.parameters())
                    response_optimizer = torch.optim.AdamW(d1_parameters, lr=.002, weight_decay=.01)
                tick = time.monotonic()
                if args.load_run:
                    saved = torch.load(args.load_run / f'{seed}-{fraction}-{arm}.pt',
                                       map_location=device, weights_only=False)
                    np.testing.assert_array_equal(saved['windows'], ix)
                    model.load_state_dict(saved['model'])
                    other.load_state_dict(saved['other'])
                for step in range(1, 1 if args.load_run else args.steps + 1):
                    d1_loss = None
                    if args.rfst and arm != 'd2_only':
                        pick = picks[step - 1]
                        z = d1_state[pick]
                        delta_hat = head(response(z, d1_metadata[pick]) - z)
                        response_loss = (delta_hat[:, d1_mask] - d1_delta[pick][:, d1_mask]).square().mean()
                        response_optimizer.zero_grad(set_to_none=True)
                        response_loss.backward()
                        torch.nn.utils.clip_grad_norm_(d1_parameters, 5.)
                        response_optimizer.step()
                        d1_loss = response_loss.detach()
                    optimizer.zero_grad(set_to_none=True)
                    loss = training_step(model, other, arm, a[ix], b[ix], c[ix], k1[ix], k2[ix], weight)
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(parameters, 5.)
                    optimizer.step()
                    if step == 1 or step % 100 == 0 or step == args.steps:
                        if not torch.isfinite(grad):
                            raise FloatingPointError('nonfinite gradient')
                        curves.append(dict(seed=seed, fraction=fraction, arm=arm, step=step,
                                           train_loss=loss.item(), gradient_norm=grad.item(),
                                           **({'d1_loss': d1_loss.item()} if d1_loss is not None else {})))
                with torch.no_grad():
                    middle = model(a, k1)
                    last = other(a if arm == 'direct' else middle, k2)
                    hard = other(b, k2)
                    half = other((b + middle) * .5, k2)
                    states = [z.cpu().numpy().astype(float) for z in (middle, last, hard, half)]
                mid, end, observed_update, half_update = states
                if args.rollout_diagnostics and arm != 'direct':
                    values = rollout_error(other, middle, b, last, hard, c, k2)
                    for i in np.flatnonzero(~fit):
                        row = rows[i]
                        diagnostics.append(dict(
                            seed=seed, fraction=fraction, arm=arm, edge=row['edge_index'],
                            role=row['role'], culture=groups[i, 0], trajectory=groups[i, 1],
                            component=row['component'],
                            **{key: value[i].item() for key, value in values.items()}))
                if not args.load_run:
                    checkpoint = {'model': model.state_dict(), 'other': other.state_dict(),
                                  'optimizer': optimizer.state_dict(), 'windows': ix, 'step': args.steps}
                    if args.rfst and arm != 'd2_only':
                        checkpoint.update(response=response.state_dict(), response_head=head.state_dict(),
                                          response_optimizer=response_optimizer.state_dict())
                    torch.save(checkpoint, args.out / f'{seed}-{fraction}-{arm}.pt')
                    curves[-1]['elapsed_seconds'] = time.monotonic() - tick
                    curves[-1]['parameters'] = sum(p.numel() for p in parameters)
                for task, label in (('absolute', y), ('disjoint_delta', dy)):
                    def reader(source):
                        if args.reader_kernel:
                            train = source[use]
                            train_weight = probe.weights(g)
                            root = np.sqrt(train_weight / train_weight.mean())
                            group_mean = common_by_context(schedule, use, label, groups, probe.weights)

                            def radial(query, context):
                                distances = np.square(query[:, None] - train[None]).mean(axis=-1)
                                support = (context @ schedule[use].T) > 0
                                return np.exp(-distances / 2) * support

                            gram = root[:, None] * radial(train, schedule[use]) * root
                            coeff = root[:, None] * np.linalg.solve(gram + 10 * np.eye(len(train)),
                                                                     root[:, None] * (label - group_mean)[use])
                            baseline = np.linalg.lstsq(schedule[use], group_mean[use], rcond=None)[0]

                            def predict_kernel(design):
                                condition, query = design[:, :len(unique)], design[:, len(unique):]
                                return condition @ baseline + radial(query, condition) @ coeff

                            return predict_kernel
                        return probe.Ridge(np.c_[schedule[use], source[use]], label[use], g, 100, len(unique))
                    def predict(fitted, x):
                        return fitted(np.c_[schedule, x])
                    read_mid, read_end = reader(x1), reader(x2)
                    common = common_by_context(schedule, use, label, groups, probe.weights)
                    arms = {'common': common, 'observed': predict(read_mid, x1),
                            'predicted': predict(read_mid, mid), 'no_first_update': predict(read_mid, x0),
                            'direct_ridge': predict(reader(x0), x0), 'rollout': predict(read_end, end)}
                    if arm != 'direct':
                        arms.update(hard_update=predict(read_end, observed_update),
                                    half_update=predict(read_end, half_update))
                    if args.reader_match_prediction:
                        matched_reader = reader(mid)
                        arms.update(matched_predicted=predict(matched_reader, mid),
                                    matched_observed=predict(matched_reader, x1))
                    swapped = [predict(read_mid, np.stack([means[pid] for pid in draw])) for draw in swaps]
                    errors = {name: probe.mean_losses(pred, label, observed) for name, pred in arms.items()}
                    errors['swapped'] = np.mean([probe.mean_losses(pred, label, observed) for pred in swapped], axis=0)
                    if args.archive_swaps:
                        predictions[f'{seed}/{fraction}/{arm}/{task}/swapped'] = np.stack(swapped).astype('f4')
                    energy = {name: probe.mean_losses(arms[name] - common, np.zeros_like(label), observed)
                              for name in ('observed', 'predicted', 'rollout')}
                    for i in np.flatnonzero(~fit):
                        row = rows[i]
                        rec = dict(seed=seed, fraction=fraction, transition=arm, task=task, n_train=len(ix),
                                   edge=row['edge_index'], role=row['role'], culture=groups[i, 0],
                                   trajectory=groups[i, 1], component=row['component'], study=row['background_id'])
                        rec.update(errors={k: float(v[i]) for k, v in errors.items()})
                        for name in ('observed', 'predicted', 'rollout'):
                            rec[f'{name}_energy'] = float(energy[name][i])
                            rec[f'{name}_alignment'] = float((errors['common'][i] + energy[name][i] - errors[name][i]) / 2)
                        records.append(rec)
                    for name, pred in arms.items():
                        predictions[f'{seed}/{fraction}/{arm}/{task}/{name}'] = pred.astype('f4')
            print(f'{seed=} {fraction=} windows={len(ix)}', flush=True)
    np.savez_compressed(args.out / 'predictions.npz', **predictions)
    with (args.out / 'per_edge.jsonl').open('w') as stream:
        stream.writelines(json.dumps(r) + '\n' for r in records)
    result = dict(representation=args.representation, device=torch.cuda.get_device_name(),
                  torch=torch.__version__, peak_allocated=torch.cuda.max_memory_allocated(),
                  elapsed_seconds=time.monotonic() - started, split_sha256=digest, curves=curves,
                  adaptation=adaptation,
                  confirmation_units=0, n_windows=len(rows), n_train=int(fit.sum()),
                  training_components=len({r['component'] for r, u in zip(rows, fit) if u}))
    (args.out / 'run.json').write_text(json.dumps(result, indent=2) + '\n')
    if args.rollout_diagnostics:
        (args.out / 'rollout_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=Path('/root/autodl-tmp/lw_protocol_20261207'))
    parser.add_argument('--state', type=Path, default=Path('/root/autodl-tmp/lw_state_002'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', default=1000, type=int)
    parser.add_argument('--seeds', nargs='+', default=[7, 17, 29], type=int)
    parser.add_argument('--fractions', nargs='+', default=[.25, .5, 1.], type=float)
    parser.add_argument('--arms', nargs='+', default=['teacher', 'stopped', 'bptt', 'mixed',
                                                       'direct', 'independent', 'rank4'])
    parser.add_argument('--representation', choices=['pca', 'inherit', 'reset'], default='pca')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--axis', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--mask-coverage-npz', type=Path)
    parser.add_argument('--load-run', type=Path)
    parser.add_argument('--reader-kernel', action='store_true')
    parser.add_argument('--reader-match-prediction', action='store_true')
    parser.add_argument('--rollout-diagnostics', action='store_true')
    parser.add_argument('--archive-swaps', action='store_true')
    parser.add_argument('--adapt-steps', type=int, default=0)
    parser.add_argument('--joint-schedule', choices=['sequential', 'interleaved'])
    parser.add_argument('--rfst', action='store_true')
    args = parser.parse_args()
    representation_files = (args.axis, args.checkpoint, args.model_dir)
    if args.representation == 'pca' and (any(representation_files) or args.mask_coverage_npz):
        parser.error('PCA does not accept checkpoint or encoder-axis options')
    if args.representation != 'pca' and not all(representation_files):
        parser.error('inherit and reset require --axis, --checkpoint and --model-dir')
    if args.adapt_steps < 0 or (args.adapt_steps and (args.representation == 'pca' or args.load_run)):
        parser.error('adaptation needs a new encoder-based training run and a positive step count')
    if args.joint_schedule and (not args.adapt_steps or not args.mask_coverage_npz):
        parser.error('joint schedule requires --adapt-steps and --mask-coverage-npz')
    if args.rfst and (args.representation != 'inherit' or not args.mask_coverage_npz or
                      args.adapt_steps or args.load_run or args.rollout_diagnostics or
                      set(args.arms) != {'d2_only', 'encoder_only', 'shared_basis'}):
        parser.error('RFST requires a frozen inherited encoder, a response cache and the three RFST arms')
    run(args)





