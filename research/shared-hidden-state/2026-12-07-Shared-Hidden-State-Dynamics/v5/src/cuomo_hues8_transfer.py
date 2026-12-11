"""Fit on Cuomo daily windows and score HUES8 without fitting on its labels."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from e04_model import MaskedCellEncoder
from gse114412_external import load_bags
from natural_gpu import Transition, training_step


def run(prior, state, external, checkpoint, axis_path):
    sys.path[:0] = [str(prior / 'code'), str(state / 'code')]
    import probe
    from matched_rollout import strict_rows, row_groups, common_by_context

    evidence = prior / 'evidence'
    manifest_path = evidence / 'split_manifest.json'
    assert probe.digest(manifest_path) == '334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17'
    manifest, _, _, clouds, masks = probe.load(manifest_path, True)
    lookup = {row['edge_index']: row for row in manifest['edges']}
    previous = {(r['role'], r['trajectory_id'], r['target_id']): r for r in lookup.values()}
    with np.load(evidence / 'development-final/predictions.npz') as dev, \
            np.load(evidence / 'historical-7/predictions.npz') as history:
        candidates = [lookup[int(history['edge'][i])] for i in strict_rows(dev, history)]
    rows = [r for r in candidates if r['role'] == 'fit' and r['background_id'] == 'Cuomo']
    first = [previous['fit', r['trajectory_id'], r['source_id']] for r in rows]
    assert len(rows) == 44
    assert all(r['source_time_hours'] in (0, 24) and r['elapsed_hours'] == 24 for r in first)
    assert all(r['elapsed_hours'] == 24 and r['condition_id'] == 'natural' for r in rows + first)
    ids = [[r['source_id'] for r in first], [r['source_id'] for r in rows], [r['target_id'] for r in rows]]
    populations = sorted(set(sum(ids, [])))
    with axis_path.open() as stream:
        axis = list(csv.DictReader(stream, delimiter='\t'))
    with np.load(Path(manifest['source']) / 'edges.npz', allow_pickle=False) as data:
        index = {name: i for i, name in enumerate(data['feature_names'].tolist())}
    columns = [index[r['ensembl']] for r in axis]
    target_bags, target_mask = load_bags(external / 'GSE114412_Stage_5.all.cell_metadata.tsv.gz',
                                        external / 'GSE114412_Stage_5.raw_indrops_counts.tsv.gz',
                                        [r['symbol'] for r in axis], np.random.default_rng(20261208))
    mask = target_mask & np.logical_and.reduce([masks[p][columns] for p in populations])
    batches = sorted({batch for batch, _ in target_bags})
    target_keys = [(batch, day) for batch in batches for day in range(2)]
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    fields = ('genes', 'width', 'latent', 'depth', 'mode')
    encoder = MaskedCellEncoder(**{key: saved['config'][key] for key in fields}).cuda().eval()
    encoder.load_state_dict(saved['model'])
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device='cuda')
    visible = torch.as_tensor(mask, device='cuda')
    with torch.no_grad():
        def encode(bag):
            return encoder.encode(tensor(bag), visible).mean(0).cpu().numpy().astype(float)

        train_latent = {p: encode(clouds[p][::2, columns]) for p in populations}
        # Compute causal start inputs before reading the external middle and endpoint labels.
        target_start = np.stack([encode(target_bags[batch, day][:32]) for batch, day in target_keys])
        target_mid = np.stack([encode(target_bags[batch, day + 1][:32]) for batch, day in target_keys])
    center = np.stack(list(train_latent.values())).mean(0)
    scale = np.stack(list(train_latent.values())).std(0).clip(min=1e-4)
    a, b, c = [tensor((np.stack([train_latent[p] for p in leg]) - center) / scale) for leg in ids]
    initial = tensor((target_start - center) / scale)
    schedule = np.eye(2)[[int(r['source_time_hours'] / 24) for r in first]]
    target_schedule = np.eye(2)[[day for _, day in target_keys]]
    groups = row_groups(rows)
    weights = tensor(probe.weights(groups))
    weights /= weights.sum()
    tr_context = [tensor(np.c_[schedule, np.full(len(rows), leg)]) for leg in (0, 1)]
    te_context = [tensor(np.c_[target_schedule, np.full(len(target_keys), leg)]) for leg in (0, 1)]
    source_y = np.stack([clouds[p][:, columns].mean(0, dtype=float) for p in ids[2]])
    source_ref = np.stack([clouds[p][1::2, columns].mean(0, dtype=float) for p in ids[1]])
    target_y = np.stack([target_bags[batch, day + 2].mean(0) for batch, day in target_keys])
    target_ref = np.stack([target_bags[batch, day + 1][32:].mean(0) for batch, day in target_keys])
    target_x = np.stack([target_bags[key][:32].mean(0) for key in target_keys])
    target_groups = np.array([(str(batch), str(day)) for batch, day in target_keys])
    results = []
    for seed in (7, 17, 29):
        for arm in ('bptt', 'direct'):
            torch.manual_seed(seed)
            model = Transition(a.shape[1], tr_context[0].shape[1]).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
            for _ in range(1000):
                optimizer.zero_grad(set_to_none=True)
                loss = training_step(model, model, arm, a, b, c, *tr_context, weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                mid = model(initial, te_context[0])
                end = model(initial if arm == 'direct' else mid, te_context[1])
            observed_mid = (target_mid - center) / scale
            predicted_mid = mid.cpu().numpy()
            for task, y, measured, persistence in (
                ('absolute', source_y, target_y, target_x),
                ('disjoint_delta', source_y - source_ref, target_y - target_ref, target_x - target_ref),
            ):
                def read(train_state, test_state):
                    reader = probe.Ridge(np.c_[schedule, train_state], y, groups, 100, 2)
                    return reader(np.c_[target_schedule, test_state])

                common = common_by_context(schedule, np.ones(len(rows), dtype=bool), y, groups, probe.weights)
                context_mean = np.linalg.lstsq(schedule, common, rcond=None)[0]
                estimates = dict(common=target_schedule @ context_mean, persistence=persistence,
                                 observed=read(b.cpu().numpy(), observed_mid),
                                 predicted=read(b.cpu().numpy(), predicted_mid),
                                 rollout=read(c.cpu().numpy(), end.cpu().numpy()))
                estimates.update(target_reader_observed=np.empty_like(measured),
                                 target_reader_predicted=np.empty_like(measured),
                                 target_common=np.empty_like(measured))
                for held in batches:
                    test = np.array([batch == held for batch, _ in target_keys])
                    design = np.c_[target_schedule, observed_mid]
                    fitted = probe.Ridge(design[~test], measured[~test], target_groups[~test], 100, 2)
                    estimates['target_reader_observed'][test] = fitted(design[test])
                    estimates['target_reader_predicted'][test] = fitted(
                        np.c_[target_schedule, predicted_mid][test])
                    for day in range(2):
                        same_day = target_schedule[:, day].astype(bool)
                        estimates['target_common'][test & same_day] = measured[~test & same_day].mean(0)
                for i, (batch, day) in enumerate(target_keys):
                    mse = {name: float(np.square(v[i, mask] - measured[i, mask]).mean())
                           for name, v in estimates.items()}
                    assert np.isfinite(list(mse.values())).all()
                    results.append(dict(seed=seed, batch=batch, stage_start_day=day, arm=arm, task=task, mse=mse))
    return dict(source_windows=len(rows), target_windows=len(target_keys), target_batches=batches,
                source_schedule_hours=[[0, 24, 48], [24, 48, 72]], measured_genes=int(mask.sum()),
                target_labels_used_for_source_fit=0, target_readout_fit_windows_per_fold=2,
                device=torch.cuda.get_device_name(), results=results)


if __name__ == '__main__':
    prior, state, external, checkpoint, axis, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(run(prior, state, external, checkpoint, axis), indent=2) + '\n')
