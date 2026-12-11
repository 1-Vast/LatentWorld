"""Grouped retrospective D1 training on observed sci-Plex3 physical wells."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
import torch
from torch import nn

from e04_model import MaskedCellEncoder


MATCH = ['cell_line', 'hours', 'perturbation', 'nM']
PHYSICAL = ['cell_line', 'replicate', 'plate', 'hours']


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, content):
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(content, indent=2) + '\n')
    tmp.replace(path)


def categories(node):
    codes = node['codes'][:]
    return np.append(node['categories'].asstr()[:], '')[codes]


def audit(data, labels, control_map, args):
    assert len(data['row_to_well']) == data['n'].sum()
    assert np.array_equal(np.bincount(data['row_to_well']), data['n'])
    with h5py.File(args.raw) as raw:
        assert raw['X'].attrs['shape'][0] == len(data['row_to_well'])
        obs = raw['obs']
        obs_fields = {key: categories(obs[key]) for key in ['cell_line', 'replicate', 'plate', 'perturbation', 'well']}
        for key, raw_key in [('hours', 'time'), ('nM', 'dose_value')]:
            obs_fields[key] = obs[raw_key][:].astype(str)
        for key, value in obs_fields.items():
            assert np.array_equal(value, labels[key].to_numpy()[data['row_to_well']]), key
        assert obs['_index'].shape[0] == len(set(obs['_index'].asstr()[:]))
        assert set(categories(obs['dose_unit'])) == {'nM'}
        raw_genes = categories(raw['var/ensembl_id'])
        mapped = data['raw_column'][data['observed']]
        assert np.array_equal(raw_genes[mapped], data['genes'][data['observed']])
        assert len(np.unique(mapped)) == len(mapped)
        gene_counts = Counter(raw_genes)
        assert all(gene_counts[gene] == 1 for gene in data['genes'][data['observed']])
    verified_keys = labels[PHYSICAL].agg('|'.join, axis=1)
    matched = labels.source_id.ge(0)
    assert np.array_equal(verified_keys[matched].to_numpy(), data['source_keys'][labels.loc[matched, 'source_id']])
    controls = labels.loc[labels.is_control]
    assert not labels.loc[matched].duplicated(['plate', 'well']).any()
    for group, rows in control_map.items():
        weights = data['n'][rows]
        assert abs(np.average(data['mean'][rows], weights=weights, axis=0) - data['source'][group]).max() < 2e-6
    treated = labels.loc[matched & ~labels.is_control]
    strict_counts = treated.groupby(MATCH + ['replicate']).size()
    assert (strict_counts == 1).all()
    return {
        'study': 'GSE139944', 'cache': str(args.cache), 'cache_sha256': sha256(args.cache), 'raw': str(args.raw),
        'raw_bytes': args.raw.stat().st_size, 'raw_obs_aligned_and_unique': True, 'raw_gene_axis_verified': True,
        'physical_well_key': ['plate', 'well'], 'well_names_reused_across_plates': bool(labels.loc[matched].well.duplicated().any()),
        'study_count': 1, 'cells_all': int(data['n'].sum()), 'genes_masked': data['genes'][~data['observed']].tolist(),
        'genes_observed': int(data['observed'].sum()), 'treated_wells': len(treated), 'treated_cells': int(treated.cells.sum()),
        'control_wells': len(controls), 'control_cells': int(controls.cells.sum()), 'plate_reference_groups': len(control_map),
        'control_wells_per_group': dict(Counter(map(len, control_map.values()))),
        'control_cells_per_well_range': [int(controls.cells.min()), int(controls.cells.max())],
        'unmatched_rows': labels.loc[~matched].to_dict(orient='records'), 'replicates': sorted(treated.replicate.unique()),
        'line_hours': [{'cell_line': line, 'hours': hours, 'wells': int(count)}
                       for (line, hours), count in treated.groupby(['cell_line', 'hours']).size().items()],
        'strict_swap': 'DATA_BLOCKED on replicate holdouts: one treatment endpoint per train background/action/dose/hour',
        'strict_strata_with_two_treatment_wells_in_one_replicate': int((strict_counts >= 2).sum()),
        'verified_dependencies': ['raw cell identity', 'physical vehicle wells', 'plate', 'reported replicate'],
        'unresolved_dependencies': ['culture batches upstream of reported replicate', 'sequencing/library links across reported replicates'],
    }


def splits(treat, cfg):
    for rep in cfg['test_replicates']:
        held = treat.replicate == rep
        yield f'hold_{rep}', treat.loc[~held], treat.loc[held], cfg['seeds']
    at_24 = treat.loc[treat.hours.eq('24.0')]
    for line in cfg['test_backgrounds_24h']:
        held = at_24.cell_line == line
        yield f'hold_{line}_24h', at_24.loc[~held], at_24.loc[held], cfg['line_holdout_seeds']


def orient(rows, control_map):
    sides = np.repeat(rows.index.to_numpy(), 2)
    ref = np.stack([control_map[g] for g in rows.source_id.to_numpy()])
    return sides, ref.ravel(), ref[:, ::-1].ravel()


def descriptors(labels, train, test):
    # Vocabulary and units are frozen using training observations plus known metadata units.
    result = []
    for rows in (train, test):
        cols = []
        for key in ['cell_line', 'perturbation']:
            allowed = np.unique(labels.loc[train, key])
            cols.append((labels.loc[rows, key].to_numpy()[:, None] == allowed).astype('f4'))
        cols.append((np.log10(labels.loc[rows, 'nM'].to_numpy(dtype='f4'))[:, None] - 3) / 2)
        cols.append((labels.loc[rows, 'hours'].to_numpy(dtype='f4')[:, None] - 24) / 48)
        result.append(np.concatenate(cols, axis=1))
    return result


def common_predictions(labels, src, tr_y, tr_delta, test_rows, train_rows, exclude_plate=False):
    levels = [MATCH, MATCH[1:], ['cell_line', 'hours', 'nM'], ['hours', 'nM'], ['hours'], []]
    keys = labels.loc[train_rows].reset_index(drop=True)
    test_keys = labels.loc[test_rows].reset_index(drop=True)
    abs_pred = np.empty((len(test_rows), tr_y.shape[1]), dtype='f4')
    delta_pred = np.empty_like(abs_pred)
    levels_used = np.full(len(test_rows), -1)
    for level, level_keys in enumerate(levels):
        groups = keys.groupby(level_keys, sort=False).indices if level_keys else {None: np.arange(len(keys))}
        for i in np.flatnonzero(levels_used < 0):
            row = test_keys.iloc[i]
            values = tuple(row[level_keys])
            group = values[0] if len(values) == 1 else (values or None)
            members = groups.get(group, [])
            if not len(members):
                continue
            members = np.asarray(members)
            if exclude_plate:
                members = members[src[members] != row.source_id]
            if len(members):
                abs_pred[i] = tr_y[members].mean(axis=0)
                delta_pred[i] = tr_delta[members].mean(axis=0)
                levels_used[i] = level
    assert (levels_used >= 0).all()
    return abs_pred, delta_pred, levels_used


class ConditionalModel(nn.Module):
    def __init__(self, config, conditions):
        super().__init__()
        self.encoder = MaskedCellEncoder(**config)
        state = config['latent']
        self.condition = nn.Sequential(nn.Linear(conditions, state), nn.GELU(), nn.Linear(state, state))
        self.readout = nn.Sequential(nn.Linear(state * 3, 256), nn.GELU(), nn.Linear(256, config['genes']))

    def predict(self, z, metadata):
        context = self.condition(metadata)
        return self.readout(torch.cat([z, context, z * context], dim=-1)).float()


def np_tensor(array):
    return torch.as_tensor(array, device='cuda')


def train_arm(args, cfg, fold_dir, label, seed, tr, te, static, obs, checkpoint, domain_mean):
    arm_dir = fold_dir / f'{label}-s{seed}'
    arm_dir.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    encoder_config = checkpoint['config'] if checkpoint is not None else cfg['encoder']
    model = ConditionalModel(encoder_config, conditions=tr['c'].shape[1]).cuda()
    if checkpoint is not None:
        model.encoder.load_state_dict(checkpoint['model'])
    else:
        model.encoder.mean.copy_(static.mean(0))
        model.encoder.scale.copy_(static.std(0).clamp_min(.1))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], fused=True)
    resume = arm_dir / 'last.pt'
    start, elapsed_before = 0, 0
    static_seen = torch.zeros(len(static), device='cuda', dtype=torch.bool)
    label_seen = torch.zeros(len(tr['x']), device='cuda', dtype=torch.bool)
    if resume.exists():
        state = torch.load(resume, map_location='cuda', weights_only=False)
        expected = (args.steps, seed, label, args.init_sha, cfg)
        if state['run_config'] != expected:
            raise ValueError('Checkpoint configuration differs from requested run')
        start, elapsed_before = state['step'], state['elapsed']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        static_seen, label_seen = state['static_seen'], state['label_seen']
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    start = args.steps if label == 'B0_static_external' else start
    supervised = label not in {'B0_static_external', 'B1_static_wells'}
    for step in range(start + 1, args.steps + 1):
        row = torch.randint(len(tr['x']), (cfg['batch_size'],), device='cuda')
        obs_rows = torch.randint(len(static), (cfg['batch_size'],), device='cuda')
        static_seen[obs_rows] = True
        still_visible = (torch.rand((len(obs_rows), len(obs)), device='cuda') > .25) & obs
        mask = (~still_visible) & obs
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            stat_hat, _, _ = model.encoder(static[obs_rows], still_visible)
            stat_target = model.encoder.standardized(static[obs_rows])
            stat_mse = (stat_hat - stat_target).square()[mask].mean()
            x = tr['x'][row]
            state = model.encoder.encode(x, obs.expand_as(x))
            raw = model.predict(state, tr['c'][row])
            d = raw if label != 'direct_endpoint' else raw + domain_mean - x
            end = d + x
            wanted_d = tr['d'][row] if label != 'B4_common_supervision' else tr['common_d'][row]
            wanted_y = tr['y'][row] if label != 'B4_common_supervision' else x + wanted_d
            endpoint_mse = (end - wanted_y).square()[:, obs].mean()
            response_mse = (d - wanted_d).square()[:, obs].mean()
            weight = cfg['joint_weights']
            loss = weight['static'] * stat_mse
            if supervised:
                label_seen[row] = True
                loss = loss + weight['endpoint'] * endpoint_mse + weight['difference'] * response_mse
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        if step % cfg['log_every'] == 0 or step in {1, args.steps}:
            elapsed = elapsed_before + time.perf_counter() - tick
            log = {'step': step, 'loss': float(loss), 'static_mse': float(stat_mse), 'grad_norm': float(norm),
                   'endpoint_loss': float(endpoint_mse) if supervised else None,
                   'difference_loss': float(response_mse) if supervised else None,
                   'elapsed': elapsed, 'samples_per_second': (step * cfg['batch_size']) / elapsed,
                   'max_mib': torch.cuda.max_memory_allocated() / 2**20,
                   'static_wells_seen': int(static_seen.sum()), 'labeled_orientations_seen': int(label_seen.sum())}
            print(f'{fold_dir.name}/{label}/{seed}: {json.dumps(log)}', flush=True)
            with (arm_dir / 'curve.jsonl').open('a') as handle:
                handle.write(json.dumps(log) + '\n')
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step,
                        'elapsed': elapsed, 'cuda_rng': torch.cuda.get_rng_state(),
                        'static_seen': static_seen, 'label_seen': label_seen,
                        'run_config': (args.steps, seed, label, args.init_sha, cfg)}, resume.with_suffix('.pt.part'))
            resume.with_suffix('.pt.part').replace(resume)
    with torch.no_grad():
        model.eval()
        encoded = [torch.cat([model.encoder.encode(x, obs.expand_as(x)) for x in block['x'].split(256)]) for block in (tr, te)]
        raw = model.predict(encoded[1], te['c'])
        delta = raw if label != 'direct_endpoint' else raw + domain_mean - te['x']
        head = (te['x'] + delta).cpu().numpy(), delta.cpu().numpy()
    # Independent parameters and no test fitting. A fixed representation and covariates
    # are shared by separately trained readers for the two distinct observed targets.
    matrices = [np.concatenate([block['c'].cpu().numpy(), z.cpu().numpy()], axis=1) for block, z in zip((tr, te), encoded)]
    endpoint = ridge(*matrices, (tr['y'] - tr['x']).cpu().numpy(), cfg['ridge_alpha'])
    differential = ridge(*matrices, tr['d'].cpu().numpy(), cfg['ridge_alpha'])
    reader = te['x'].cpu().numpy() + endpoint, differential
    torch.save({'model': model.encoder.state_dict(), 'config': encoder_config,
                'training_arm': label, 'e04_init_sha256': args.init_sha}, arm_dir / 'encoder.pt')
    return head, reader


def ridge(train, test, target, alpha):
    # Center inputs and outputs to fit an unpenalized intercept.
    x = train.astype('f8')
    avg_x, avg_y = x.mean(0), target.mean(0, dtype='f8')
    x -= avg_x
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += alpha
    beta = cho_solve(cho_factor(gram, check_finite=False), x.T @ (target - avg_y), check_finite=False)
    return ((test - avg_x) @ beta + avg_y).astype('f4')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--checkpoint-axis', type=Path)
    parser.add_argument('--fold')
    parser.add_argument('--arms', nargs='+')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--train-plates', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    args.steps = cfg['steps'] if args.steps is None else args.steps
    checkpoint = None
    args.init_sha = None
    torch.set_float32_matmul_precision('high')
    data = dict(np.load(args.cache))
    labels = pd.DataFrame(data['labels'], columns=data['fields'])
    labels['source_id'], labels['is_control'], labels['cells'] = data['source_id'], data['is_control'], data['n']
    controls = labels.loc[labels.is_control]
    control_map = {int(k): v.sort_values('well').index.to_numpy() for k, v in controls.groupby('source_id')}
    assert all(len(rows) == 2 for rows in control_map.values())
    write_json(args.out / 'audit.json', audit(data, labels, control_map, args))
    if args.checkpoint:
        with args.checkpoint_axis.open(newline='') as handle:
            axis = [row['ensembl'] for row in csv.DictReader(handle, delimiter='\t')]
        if not np.array_equal(axis, data['genes']):
            raise ValueError('Initialization and assay use different frozen gene order')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        args.init_sha = sha256(args.checkpoint)
    mean = data['mean']
    obs = np_tensor(data['observed'])
    eligible = labels.loc[labels.source_id.ge(0) & ~labels.is_control]
    run = {'config_sha256': sha256(args.config), 'init_path': str(args.checkpoint) if checkpoint else None,
           'init_sha256': args.init_sha, 'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
           'steps': args.steps, 'arm_filter': args.arms, 'train_plates': args.train_plates}
    write_json(args.out / 'run.json', run)
    for fold, train, test, seeds in splits(eligible, cfg):
        if args.fold and fold != args.fold:
            continue
        if args.seed is not None:
            seeds = [args.seed]
        if args.train_plates:
            groups = np.sort(train.source_id.unique())
            keep = np.random.default_rng(20261208).permutation(groups)[:args.train_plates]
            train = train.loc[train.source_id.isin(keep)]
        fold_dir = args.out / fold
        fold_dir.mkdir(exist_ok=True)
        train_y, train_x, train_ref = orient(train, control_map)
        test_y, test_x, test_ref = orient(test, control_map)
        assert len(np.intersect1d(np.r_[train_y, train_x, train_ref], np.r_[test_y, test_x, test_ref])) == 0
        assert np.all(test_x != test_ref) and np.all(train_x != train_ref)
        train_static = np.unique(np.r_[train_y, train_x, train_ref])
        train_c, test_c = descriptors(labels, train_y, test_y)
        train_delta, test_delta = mean[train_y] - mean[train_ref], mean[test_y] - mean[test_ref]
        train_sid = labels.loc[train_y, 'source_id'].to_numpy()
        test_sid = labels.loc[test_y, 'source_id'].to_numpy()
        common_abs, common_delta, levels = common_predictions(labels, train_sid, mean[train_y], train_delta, test_y, train_y)
        _, common_d_train, train_levels = common_predictions(labels, train_sid, mean[train_y], train_delta, train_y, train_y, exclude_plate=True)
        manifest = {'train_groups': train.source_id.unique().tolist(), 'test_groups': test.source_id.unique().tolist(),
                    'train_wells': len(train), 'test_wells': len(test), 'seeds': seeds,
                    'train_treatment_cells': int(train.cells.sum()), 'test_treatment_cells': int(test.cells.sum()),
                    'train_static_wells': len(train_static), 'train_static_cells': int(data['n'][train_static].sum()),
                    'fold_type': 'reported_replicate' if 'rep' in fold else 'held_line_24h',
                    'common_backoff_train_orientations': dict(Counter(train_levels.tolist())),
                    'common_backoff_test_orientations': dict(Counter(levels.tolist())),
                    'test_uses_matched_control_as_input': True, 'test_treatment_labels_used_for_fit': False}
        write_json(fold_dir / 'split.json', manifest)
        labels.loc[np.unique(np.r_[train_y, train_x, train_ref, test_y, test_x, test_ref])].to_csv(fold_dir / 'wells.csv', index_label='cache_row')
        np.savez_compressed(fold_dir / 'targets.npz', endpoint=mean[test_y], differential=test_delta, observed=data['observed'],
                            control_distance=mean[test_x] - mean[test_ref], test_sid=test_sid,
                            test_y=test_y, test_x=test_x, test_ref=test_ref, train_y=train_y, train_x=train_x, train_ref=train_ref,
                            line=labels.loc[test_y, 'cell_line'].to_numpy(dtype=str), hours=labels.loc[test_y, 'hours'].to_numpy(dtype=str),
                            perturbation=labels.loc[test_y, 'perturbation'].to_numpy(dtype=str), dose=labels.loc[test_y, 'nM'].to_numpy(dtype=str),
                            common_delta=common_delta, common_abs=common_abs)
        baselines = {'common_endpoint': (common_abs, common_delta), 'common_response': (mean[test_x] + common_delta, common_delta),
                     'persistence': (mean[test_x], np.zeros_like(test_delta))}
        for label, feats in {'ridge_metadata': (train_c, test_c),
                             'ridge_state': (np.c_[train_c, mean[train_x]], np.c_[test_c, mean[test_x]])}.items():
            baselines[label] = (mean[test_x] + ridge(*feats, mean[train_y] - mean[train_x], cfg['ridge_alpha']),
                                ridge(*feats, train_delta, cfg['ridge_alpha']))
        for label, (endpoint, differential) in baselines.items():
            np.savez_compressed(fold_dir / f'{label}.npz', endpoint=endpoint, differential=differential)
        tr = {k: np_tensor(v) for k, v in dict(x=mean[train_x], y=mean[train_y], d=train_delta, c=train_c, common_d=common_d_train).items()}
        te = {k: np_tensor(v) for k, v in dict(x=mean[test_x], c=test_c).items()}
        static = np_tensor(mean[train_static])
        arm_list = args.arms or ['B1_static_wells', 'B2_true_response', 'B4_common_supervision', 'direct_endpoint']
        if checkpoint is not None and args.arms is None:
            arm_list = ['B0_static_external', *arm_list]
        for seed in seeds:
            for label in arm_list:
                if label == 'B0_static_external' and checkpoint is None:
                    raise ValueError('B0 requires an E04 initialization checkpoint')
                head, reader = train_arm(args, cfg, fold_dir, label, seed, tr, te, static, obs, checkpoint, tr['y'].mean(0))
                if label not in {'B0_static_external', 'B1_static_wells'}:
                    np.savez_compressed(fold_dir / f'{label}-s{seed}-head.npz', endpoint=head[0], differential=head[1])
                np.savez_compressed(fold_dir / f'{label}-s{seed}-reader.npz', endpoint=reader[0], differential=reader[1])
    write_json(args.out / 'finished.json', run)


if __name__ == '__main__':
    main()



