"""Score frozen representation and downstream checkpoints on held observations."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scale_archive import BASE, SMALL, SEEDS
from sources import sha, write
from src.tasks.rna_prediction import decoded_rna_mean
from src.world.data import Archive, GeneStats
from src.world.training import load_world, read
from src.world.trajectory import advance, load_stepper, paths


HISTORY = Path('official/history')
FITS = Path('scale_fits')
STORE = Path('studies/scale_read')
EVIDENCE = Path('evidence')
ATLAS_CAP = 32


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (EVIDENCE / name).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def group_mean(values, groups):
    return np.array([values[groups == group].mean() for group in np.unique(groups)])


def interval(values):
    rng = np.random.default_rng(721)
    draws = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return dict(lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)))


def error(prediction, target):
    return np.sqrt(np.mean(np.square(prediction.astype(np.float64) - target), axis=-1))


def official():
    prod, drug = BASE / 'production/artifacts', BASE / 'drug'
    before = {k: load(HISTORY / (k + '.json')) for k in ('verification', 'evaluation', 'scores')}
    after = dict(verification=load(prod / 'verification.json'), evaluation=load(prod / 'evaluation.json'),
                 scores=load(drug / 'scores.json'))
    rows = []

    def entry(stage, method, historic, rerun, units):
        if historic is not None and rerun is not None:
            rows.append(dict(stage=stage, method=method, units=units, historical=historic,
                             rerun=rerun, rerun_minus_historical=rerun-historic))

    def verify_value(key):
        return before['verification'][key], after['verification'][key]

    for key in ('static_masked_rna_rmse', 'static_training_mean_rmse', 'posthoc_origin_decoder_rmse'):
        entry('1A' if key.startswith('static') else '1B', key, *verify_value(key), 'historical z')
    for i, horizon in enumerate(('1', '2')):
        a, b = [d['evaluation']['horizons'][horizon]['scores'] for d in (before, after)]
        for key in sorted(a.keys() & b.keys()):
            entry('1B', f'h{horizon}_{key}', a[key]['group_macro_rmse'], b[key]['group_macro_rmse'], 'historical z')
        a, b = verify_value('posthoc_origin_anchored_rmse')
        entry('1B', f'h{horizon}_anchored', a[i], b[i], 'historical z')
        a, b = verify_value('original_log_expression_rmse')
        for key in ('ten_observed_cells', 'all_measured_cells'):
            entry('1B', f'h{horizon}_{key}', a[key][i], b[key][i], 'log1p CP10k')
    with np.load(drug / 'predictions.npz') as arrays:
        drift = 0.
        for section in ('A', 'B'):
            a, b = [d['scores']['by_drug'][section] for d in (before, after)]
            for method in sorted(a.keys() & b.keys()):
                entry('2' + section, method, a[method]['macro'], b[method]['macro'], 'log1p CP10k')
            for method, saved in b.items():
                rmse = error(arrays[f'{section}_{method}'], arrays[f'{section}_target'])
                keys = arrays[f'{section}_keys']
                for group in np.unique(keys):
                    drift = max(drift, abs(saved['by_drug'][str(group)] - rmse[keys == group].mean()))
    if drift > 2e-6:
        raise AssertionError(f'official archived arrays fail drug score verification: {drift}')
    with np.load(prod / 'source-only.npz') as predictions, np.load(BASE / 'production/inputs/edges.npz') as edges:
        test = edges['split'] == 'test'
        target = edges['target_x'][test].mean(1)
        raw = error(predictions['expression_mean'], target)
        for h in (0, 1):
            want = after['verification']['original_log_expression_rmse']['ten_observed_cells'][h]
            np.testing.assert_allclose(raw[edges['step_index'][test] == h].mean(), want, atol=2e-6)
    table('scale_official.csv', rows)
    weights = sorted(prod.glob('*.pt')) + sorted(drug.glob('*.pt'))
    write(EVIDENCE / 'scale_official.json', dict(source=sha(__file__), matched_rows=len(rows),
          drug_archive_internal_max_abs=float(drift), checkpoints={p.name: sha(p) for p in weights},
          drug_counts=after['scores']['counts'], historical_checkpoints=before['scores']['checkpoints'],
          source_only_sha256=sha(prod / 'source-only.npz'), predictions_sha256=sha(drug / 'predictions.npz')))


def static_panels():
    with np.load(SMALL) as data:
        held = data['split'] == 'test'
        panels = [('TSP10', data['source_x'][held], data['source_valid'][held], data['group_id'][held])]
        genes = data['feature_names']
    manifest = load(EVIDENCE / 'atlas64.json')
    extras = [row for row in manifest['records'] if row['split'] in ('val', 'test') and row['axes'] == 64]
    assert len(extras) == 2
    for row in extras:
        assert sha(row['filename']) == row['sha256']
        rng = np.random.default_rng(23)
        with np.load(row['filename']) as data:
            np.testing.assert_array_equal(data['genes'], genes)
            group = data['donor']
            indices = []
            for g in np.unique(group):
                eligible = np.flatnonzero(group == g)
                indices.extend(np.sort(rng.choice(eligible, min(len(eligible), ATLAS_CAP), replace=False)))
            panels.append((f"atlas{row['index']}_{row['split']}", data['x'][indices],
                           data['valid'][indices], group[indices]))
    return panels


def static_predictions(model, stats, x, valid, tag):
    rng = torch.Generator().manual_seed(23)
    predictions, targets, groups = [], [], []
    for start in range(0, len(x), 64):
        raw = torch.from_numpy(x[start:start+64]).float()
        v = torch.from_numpy(valid[start:start+64])
        observed = v[..., None].expand_as(raw)
        num = model.encoder.gene_groups.max().item() + 1
        order = torch.rand((*v.shape, num), generator=rng).argsort(-1)
        hide = torch.zeros_like(order, dtype=torch.bool).scatter_(-1, order[..., :3], True)
        use = (hide[..., model.encoder.gene_groups] & observed).numpy()
        z, _ = model.encoder(stats.transform(raw, observed), observed, hide)
        predictions.append(np.where(use, stats.inverse(model.decoder(z)).numpy(), np.nan))
        targets.append(np.where(use, raw.numpy(), np.nan))
        groups.append(tag[start:start+len(raw)])
    return np.concatenate(predictions), np.concatenate(targets), np.concatenate(groups)


def population(archive, side, rows):
    d = archive.data
    x, valid = d[side+'_x'][rows], d[side+'_valid'][rows]
    return np.where(valid[..., None], x, 0.).sum(axis=1) / valid.sum(axis=1, keepdims=True)


def only_schedule(archive, rows, event=None, hours=None):
    info = archive.schedule_batch(rows, 'cpu')
    source = info['source']
    if event is not None:
        source['event'] = torch.full_like(source['event'], event)
    if hours is not None:
        source['elapsed_hours'] = torch.full_like(source['elapsed_hours'], hours)
    return info


def latent_shift(world, initial, first):
    return world.state_mean(first) - world.state_mean(initial)


def replace_shift(state, origin, own_shift, shift):
    z = state['z'] if origin is None else origin['z']
    return {**state, 'z': (z + (shift-own_shift)[:, None]).masked_fill(~state['valid'][..., None], 0.)}


def readout(model, stats, state):
    return stats.inverse(decoded_rna_mean(model.world, state)).numpy()


def path_control(archive, grids):
    """Validation-selected direct ridge on the same origin and full path horizon."""
    origins = {role: population(archive, 'source', grid[:, 0]) for role, grid in grids.items()}
    tr, va, te = (origins[role] for role in ('train', 'val', 'test'))
    scale = StandardScaler().fit(tr)
    a, b, c = (scale.transform(x) for x in (tr, va, te))
    out = []
    for h in range(grids['train'].shape[1]):
        train, val = (population(archive, 'target', grids[role][:, h]) for role in ('train', 'val'))
        val_groups = archive.groups[grids['val'][:, 0]]
        best = None
        for residual in (False, True):
            for alpha in (1., 30., 100., 300., 3000.):
                model = Ridge(alpha=alpha, solver='cholesky').fit(a, train-tr if residual else train)
                test_error = group_mean(error(model.predict(b)+(va if residual else 0.), val), val_groups).mean()
                if best is None or test_error < best[0]:
                    best = (test_error, model.predict(c)+(te if residual else 0.), alpha, residual)
        out.append(best[1:])
    return out


def swapped_index(identities, secondary=None):
    """Matched alternate index; -1 means that the requested swap lacks support."""
    result = np.full(len(identities), -1, dtype=int)
    for row in range(len(identities)):
        ok = (identities != identities[row])
        if secondary is not None:
            ok &= secondary == secondary[row]
        others = np.flatnonzero(ok)
        if len(others):
            result[row] = others[row % len(others)]
    return result


def forecast_path(model, stats, archive, first_rows, last_schedule, measured, train_first, group, x0, xm,
                  kind, swap_stratum=None):
    """Predict the blind path before encoding an observed restart state."""
    world = model.world
    start = world.initial_state(archive.batch(first_rows, stats, 'cpu')['source'])
    first_schedule = only_schedule(archive, first_rows)
    middle = advance(model, start, first_schedule, kind)
    final = advance(model, middle, last_schedule, 'pretreatment')
    train = world.initial_state(archive.batch(train_first, stats, 'cpu')['source'])
    train_middle = advance(model, train, only_schedule(archive, train_first), kind)
    typical = latent_shift(world, train, train_middle).mean(0, keepdim=True)
    own = latent_shift(world, start, middle)
    decoded = readout(model, stats, start)
    methods = {}

    def add(name, state, anchor=x0, origin=decoded):
        result = readout(model, stats, state)
        methods[name] = result
        methods[name+'_anchored'] = anchor + result - origin

    add('open', final)
    add('no_first', advance(model, replace_shift(middle, start, torch.zeros_like(own),
                                                 torch.zeros_like(own)), last_schedule, 'pretreatment'))
    neutral = replace_shift(middle, None, own, typical)
    add('common_shift', advance(model, neutral, last_schedule, 'pretreatment'))
    index = swapped_index(group, swap_stratum)
    swapped = replace_shift(middle, None, own, own[index.clip(min=0)])
    add('swap_shift', advance(model, swapped, last_schedule, 'pretreatment'))
    for key in ('swap_shift', 'swap_shift_anchored'):
        methods[key][index < 0] = np.nan
    actual_middle = world.initial_state(measured())
    add('restart', advance(model, actual_middle, last_schedule, 'pretreatment'),
        anchor=xm, origin=readout(model, stats, actual_middle))
    methods['persistence'] = x0
    first_decoded = readout(model, stats, middle)
    first_output = dict(open=first_decoded, open_anchored=x0+first_decoded-decoded, persistence=x0)
    return first_output, methods, index


def scale():
    STORE.mkdir(parents=True, exist_ok=True)
    prod, drug = BASE / 'production', BASE / 'drug'
    reference = read(prod / 'artifacts/representation.pt')
    frozen = GeneStats(**reference['stats'])
    e, a = Archive(prod / 'inputs/edges.npz', 'endpoint'), Archive(drug / 'wells.npz', 'endpoint')
    grids = {k: np.array(paths(e, k)) for k in ('train', 'val', 'test')}
    assert all(g.ndim == 2 and g.shape[1] == 2 for g in grids.values())
    direct = path_control(e, grids)
    panels = static_panels()
    n1, n2 = grids['test'].T
    ng = e.groups[n1]
    x0, xm = population(e, 'source', n1), population(e, 'source', n2)
    with np.load(drug / 'predictions.npz') as source, np.load(drug / 'chain-index.npz') as indices:
        archive = dict(source)
        pairs = indices['pairs']
    ae = archive['A_well_rows']
    b1, b2 = archive['B_well_rows'].T
    ag, bg = archive['A_keys'], archive['B_keys']
    aa = population(a, 'source', ae)
    bx, bm = population(a, 'source', b1), population(a, 'target', b1)
    assert np.array_equal(ae, a.indices('test'))
    np.testing.assert_array_equal(a.data['condition_id'][ae], ag)
    np.testing.assert_array_equal(a.data['condition_id'][b2], bg)
    np.testing.assert_array_equal(a.data['condition_id'][b1], bg)
    np.testing.assert_array_equal(a.data['intensity'][b1], a.data['intensity'][b2])
    assert np.all(a.data['elapsed_hours'][b1] == 24) and np.all(a.data['elapsed_hours'][b2] == 72)
    np.testing.assert_array_equal(a.data['split'][pairs[:, 0]], a.data['split'][pairs[:, 1]])
    np.testing.assert_allclose(archive['A_target'], population(a, 'target', ae), atol=2e-6)
    np.testing.assert_allclose(archive['B_target'], population(a, 'target', b2), atol=2e-6)
    btrain = pairs[a.data['split'][pairs[:, 0]] == 'train', 0]
    acontrol = ('vehicle', 'train_average_delta', 'endpoint_ridge_absolute', 'endpoint_ridge_delta')
    bcontrol = ('vehicle24', 'observed24', 'endpoint_ridge_absolute', 'endpoint_ridge_delta',
                'path_ridge_absolute', 'path_ridge_delta')
    scores, losses, completed = [], {}, {}

    def record(regime, seed, task, observations, keys, predictions, stats, output):
        output[task+'_target'], output[task+'_group'] = observations, keys.astype(str)
        for method, p in predictions.items():
            output[task+'_'+method] = p
            for unit, std in (('raw_log1p_CP10k', 1.), ('historical_z', frozen.std), ('model_z', stats.std)):
                p_loss = error(p / std, observations / std)
                eligible = np.isfinite(p_loss)
                if eligible.any():
                    by_group = group_mean(p_loss[eligible], keys[eligible])
                    scores.append(dict(regime=regime, seed=seed, task=task, method=method, units=unit,
                                       groups=len(by_group), observations=int(eligible.sum()),
                                       rmse=float(by_group.mean()), **interval(by_group)))
                    losses[regime, seed, task, method, unit] = (p_loss, keys)

    for seed in SEEDS:
        for regime in ('small', 'atlas'):
            folder = FITS / f'{regime}_{seed}'
            receipt = load(folder / 'downstream.json')
            for file, digest in receipt['weights'].items():
                assert sha(folder / file) == digest
            output = {}
            cp = read(folder / 'representation.pt')
            stat_model = load_world(cp, 'cpu').eval()
            stat_stats = GeneStats(**cp['stats'])
            assert cp['gene_groups'] == reference['gene_groups']
            for name, x, v, donor in panels:
                p, y, keys = static_predictions(stat_model, stat_stats, x, v, donor)
                output[name+'_target'], output[name+'_group'] = y, keys.astype(str)
                for method, prediction in (('masked_decode', p), ('training_mean', np.broadcast_to(stat_stats.mean, p.shape))):
                    if method == 'masked_decode':
                        output[name+'_'+method] = prediction
                    for unit, std in (('raw_log1p_CP10k', 1.), ('historical_z', frozen.std), ('model_z', stat_stats.std)):
                        sq = np.square((prediction-y)/std)
                        # A donor pools its valid masked entries before taking a square root.
                        by_group = np.array([np.sqrt(np.nanmean(sq[keys == k])) for k in np.unique(keys)])
                        scores.append(dict(regime=regime, seed=seed, task=name, method=method, units=unit,
                                           groups=len(by_group), observations=int(v.sum()),
                                           rmse=float(by_group.mean()), **interval(by_group)))
                        losses[regime, seed, name, method, unit] = (by_group, np.unique(keys))
            m, _, st = load_stepper(folder / 'natural.pt')
            first, last, swap = forecast_path(m, st, e, n1, only_schedule(e, n2),
                lambda: e.batch(n2, st, 'cpu')['source'], grids['train'][:, 0], ng, x0, xm, 'pretreatment')
            output['Jerber_swap_row'] = swap
            for h, (rows, forecasts) in enumerate(((n1, first), (n2, last))):
                forecasts['raw_panel_direct'] = direct[h][0]
                record(regime, seed, f'Jerber_h{h+1}', population(e, 'target', rows), ng, forecasts, st, output)

            for arm in ('inherit', 'reset'):
                m, _, st = load_stepper(folder / f'{arm}_a.pt')
                forecast = defaultdict(list)
                for j in range(0, len(ae), 24):
                    ids = ae[j:j+24]
                    src = a.batch(ids, st, 'cpu')['source']
                    schedule = only_schedule(a, ids)
                    initial = m.world.initial_state(src)
                    end = advance(m, initial, schedule, 'contemporaneous_control')
                    raw = readout(m, st, end)
                    rng = torch.Generator().manual_seed(300+j)
                    noise = torch.randn(len(ids), 32, m.world.config.latent, generator=rng)
                    distribution = m(src, schedule['condition'], n=32, steps=3, noise=noise)['expression']
                    forecast['native_generated'].append(st.inverse(distribution).mean(1).numpy())
                    forecast['latent_readout'].append(raw)
                    forecast['anchored_readout'].append(aa[j:j+len(ids)]+raw-readout(m, st, initial))
                combined = {k: np.concatenate(v) for k, v in forecast.items()}
                combined.update({k: archive['A_'+k] for k in acontrol})
                record(regime, seed, f'A_{arm}', archive['A_target'], ag, combined, st, output)
                for trained in ('a', 'b'):
                    m, _, st = load_stepper(folder / f'{arm}_{trained}.pt')
                    _, forecasts, swap = forecast_path(m, st, a, b1, only_schedule(a, b2, event=2, hours=48),
                        lambda: a.batch(b1, st, 'cpu')['target'], btrain, bg, bx, bm, 'contemporaneous_control')
                    state = m.world.initial_state(a.batch(b1, st, 'cpu')['source'])
                    single = advance(m, state, only_schedule(a, b1, hours=72), 'contemporaneous_control')
                    forecasts['direct72'] = readout(m, st, single)
                    forecasts['direct72_anchored'] = bx+forecasts['direct72']-readout(m, st, state)
                    forecasts.update({k: archive['B_'+k] for k in bcontrol})
                    task = f'B_after_{trained.upper()}_{arm}'
                    output[task+'_swap_row'] = swap
                    record(regime, seed, task, archive['B_target'], bg, forecasts, st, output)
            np.savez_compressed(STORE / f'{regime}_{seed}.npz', **output)
            completed[f'{regime}_{seed}'] = receipt['weights']

    paired, paired_seeds = [], defaultdict(list)

    def contrast(first, second, label):
        a_loss, a_ids = losses[first]
        b_loss, b_ids = losses[second]
        np.testing.assert_array_equal(a_ids, b_ids)
        keep = np.isfinite(a_loss) & np.isfinite(b_loss)
        if keep.any():
            delta = group_mean((a_loss-b_loss)[keep], a_ids[keep])
            paired.append(dict(regime=first[0], seed=first[1], task=first[2], method=first[3],
                               comparator=second[3], units=first[4], groups=len(delta), contrast=label,
                               rmse_saved=float(delta.mean()), **interval(delta)))
            paired_seeds[first[0], first[2], first[3], second[3], first[4], label].append((delta, a_ids[keep]))

    for key in sorted(losses):
        regime, seed, task, method, unit = key
        if regime == 'small' and unit != 'model_z':
            contrast(key, ('atlas', *key[1:]), 'atlas_over_small')
        if method in ('open', 'open_anchored'):
            for control in ('common_shift', 'swap_shift', 'no_first', 'restart', 'direct72',
                            'path_ridge_absolute', 'path_ridge_delta', 'raw_panel_direct'):
                alt = control + ('_anchored' if method.endswith('anchored') and
                                 control in ('common_shift', 'swap_shift', 'no_first', 'restart', 'direct72') else '')
                other = (regime, seed, task, alt, unit)
                if other in losses:
                    contrast(other, key, 'open_over_comparator')
            if task.startswith('B_after_A'):
                contrast(key, (regime, seed, task.replace('_A_', '_B_'), method, unit), 'calibration_over_A')
        if task.endswith('_reset'):
            contrast(key, (regime, seed, task.removesuffix('_reset')+'_inherit', method, unit), 'inherit_over_reset')
    for (regime, task, method, control, unit, label), repeats in paired_seeds.items():
        if len(repeats) != len(SEEDS):
            continue
        for _, ids in repeats[1:]:
            np.testing.assert_array_equal(repeats[0][1], ids)
        delta = np.stack([d for d, _ in repeats]).mean(axis=0)
        paired.append(dict(regime=regime, seed='mean', task=task, method=method, comparator=control,
                           units=unit, groups=len(delta), contrast=label, rmse_saved=float(delta.mean()),
                           **interval(delta)))
    table('scale_scores.csv', scores)
    table('scale_paired.csv', paired)
    write(EVIDENCE / 'scale_evaluation.json', dict(source=sha(__file__), fits=completed,
          reference=sha(drug / 'predictions.npz'), atlas_cap=ATLAS_CAP,
          jerber_direct=[dict(alpha=x[1], residual=x[2]) for x in direct],
          archive_units=dict(natural='donor', single='drug', continuation='drug with shared held plate pair'),
          raw_unit='log1p counts per 10,000', normalized='historical PBMC or model-specific training scales'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('official', 'scale'))
    torch.set_num_threads(1)
    with torch.inference_mode():
        {'official': official, 'scale': scale}[parser.parse_args().mode]()
