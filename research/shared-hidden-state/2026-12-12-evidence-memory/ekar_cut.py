"""Frozen G on EKAR wells. See evidence/ekar-cut.md for the prespecified test."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch

from sources import sha, write
from src.world.paired import PairedPopulationTransition


ROOT = Path('/root/autodl-tmp/lcw_branch_predictive_flow_20261211/ekar_source/panel')
MODEL = Path('models/population_none.pt')
OUT = Path('studies/ekar_cut')
ARMS = ('continue', 'inhibit')
NAMES = ('lag_60min', 'lag_30min', 'current')
POST = range(23, 31)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        plate, well, arm = [f[k].astype(str) for k in ('plate', 'well', 'arm')]
        y = f['y'][:, 34:189].astype(float).reshape(len(arm), 31, 5)
        assert len(np.unique(f['source_row'])) == len(arm)
    assert set(arm)==set(ARMS) and set(plate)=={'1','2','3'}
    finite = np.isfinite(y)
    eligible = finite[:, :23].all((1, 2))
    valid = finite.all(2)
    coverage, units, blocks = {}, [], []
    for day in sorted(set(plate)):
        for a in ARMS:
            rows = (plate==day) & (arm==a)
            keep = rows & eligible
            missing = ~valid[keep, 23:]
            coverage[day+'/'+a] = dict(wells=len(np.unique(well[rows])), raw=int(rows.sum()),
                eligible=int(keep.sum()), prefix_missing_frames=int((~finite[rows, :23]).sum()),
                suffix_missing_frames=int((~finite[keep, 23:]).sum()),
                missing_any_suffix_block=int(missing.any(1).sum()), missing_per_block=missing.sum(0).tolist())
        for w in np.unique(well[plate==day]):
            mask = (plate==day) & (well==w)
            a, = np.unique(arm[mask])
            keep = mask & eligible
            if not keep.any() or not valid[keep].any(0).all():
                raise ValueError(f'Unobserved well block in {path.name}, {day}/{w}')
            units.append((day, w, a))
            blocks.append([y[keep & valid[:, j], j].mean() for j in range(31)])
    day, well, arm = np.array(units).T
    return dict(day=day, well=well, arm=(arm=='inhibit').astype(int), y=np.array(blocks)), coverage


def select(panel, mask):
    return {k:v[mask] for k,v in panel.items()}


def lag(y, j):
    return y[:, j-2:j+1]


def plan(model, train, start):
    y = train['y']
    assert len(np.unique(train['day']))==2
    def edge(i, j, arm=None):
        use = slice(None) if arm is None else train['arm']==arm
        source = lag(y, i)
        return model.fit_edge(source[use], lag(y, j)[use], elapsed_hours=.5*(j-i),
                              source_reference=source if i<=22 else None, feature_names=NAMES)
    prefix = [edge(i, i+1) for i in range(start, 22)]
    after = [[edge(j-1, j, a) for j in POST] for a in range(2)]
    direct = [[edge(start, j, a) for j in POST] for a in range(2)]
    return prefix, after, edge(start, 22), direct


def outcomes(y):
    return np.stack([y[:, 23:], y[:, 23:]-y[:, 22:23]], -1)


def controls(train, start, origin):
    mean, ridge = [], []
    for a in range(2):
        rows = select(train, train['arm']==a)
        x, y = lag(rows['y'], start), outcomes(rows['y']).reshape(len(rows['y']), -1)
        _, idx, sizes = np.unique(rows['day'], return_inverse=True, return_counts=True)
        assert len(sizes)==2
        w = .5/sizes[idx]
        center, target = w@x, w@y
        scale = np.sqrt(w@(x-center)**2)
        scale[scale<1e-8] = 1.
        z = (x-center)/scale
        coef = np.linalg.solve(z.T@(w[:, None]*z)+.01*np.eye(3), z.T@(w[:, None]*(y-target)))
        ridge.append(((origin-center)/scale@coef+target).reshape(len(origin), 8, 2))
        mean.append(np.broadcast_to(target.reshape(8, 2), ridge[-1].shape))
    hold = np.zeros((len(origin), 2, 8, 2))
    hold[..., 0] = origin[:, -1, None, None]
    return dict(mean=np.stack(mean, 1), ridge=np.stack(ridge, 1), persist=hold)


def read(model, state):
    return model.readout(state).numpy()[:, -1]


def level_change(level, cut):
    return np.stack([level, level-cut[:, None, None]], -1)


def branch(model, state, after, reverse=False):
    result = {}
    for a in ((1, 0) if reverse else (0, 1)):
        current, series = state, []
        for edge in after[a]:
            current = model.step(current, edge)
            series.append(read(model, current))
        result[a] = np.stack(series, 1)
    return level_change(np.stack([result[0], result[1]], 1), read(model, state))


def blind(model, edges, train, start, origin, path):
    prefix, after, shortcut, direct = edges
    initial = model.initial_state(origin, prefix[0], feature_names=NAMES)
    state, route = initial, []
    for edge in prefix:
        state = model.step(state, edge)
        route.append(state)
    torch.save(state, path)
    cut = torch.load(path, map_location='cpu', weights_only=True)
    pred = dict(rollout=branch(model, cut, after))
    np.testing.assert_array_equal(pred['rollout'], branch(model, cut, after, reverse=True))
    blank = torch.zeros_like(cut['history'])
    pred['clear_history'] = branch(model, dict(cut, history=blank), after)
    pred['zero'] = branch(model, dict(cut, visible=blank, history=blank), after)
    moved = {k:torch.roll(cut[k], 1, dims=1) for k in ('visible','history')}
    pred['swap'] = branch(model, dict(cut, **moved), after)
    assert state['schema']==cut['schema']
    for k in ('visible', 'history'):
        assert torch.equal(state[k], cut[k])
    assert all(torch.equal(x, y) for x,y in zip(state['reference'], cut['reference']))
    level = np.stack([np.stack([read(model, model.step(initial, e)) for e in arm], 1)
                      for arm in direct], 1)
    pred['direct'] = level_change(level, read(model, model.step(initial, shortcut)))
    pred.update(controls(train, start, origin))
    trace = {k:torch.stack([s[k] for s in route]).numpy() for k in ('visible','history')}
    trace['prefix'] = np.stack([model.readout(s).numpy() for s in route], 1)
    return pred, trace, cut


def score(test, predictions, dose, day, start):
    arm, truth = test['arm'], outcomes(test['y'])
    weights = np.array([arm==a for a in range(2)], float)
    assert np.all(weights.sum(1)>0)
    weights /= weights.sum(1, keepdims=True)
    for method, pred in predictions.items():
        assert np.isfinite(pred).all()
        for k, target in enumerate(('level','change')):
            for hours in (1, 2, 4):
                j = 2*hours-1
                y, pair = truth[:, j, k], pred[:, :, j, k]
                factual = pair[np.arange(len(arm)), arm]
                actual, forecast = weights@y, weights@factual
                mse = weights@(factual-y)**2
                contrast = actual[1]-actual[0]
                mixture = weights.mean(0)@pair
                mixed = mixture[1]-mixture[0]
                yield dict(dose=dose, day=day, prefix_steps=22-start, method=method,
                           target=target, hours=hours, continue_rmse=np.sqrt(mse[0]),
                           inhibit_rmse=np.sqrt(mse[1]), factual_rmse=np.sqrt(mse.mean()),
                           arm_mean_rmse=np.sqrt(np.mean((forecast-actual)**2)),
                           continue_actual=actual[0], inhibit_actual=actual[1],
                           continue_factual=forecast[0], inhibit_factual=forecast[1],
                           continue_mixed=mixture[0], inhibit_mixed=mixture[1],
                           observed_difference=contrast, mixed_difference=mixed,
                           contrast_rmse=abs(mixed-contrast))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    model = PairedPopulationTransition.load(MODEL)
    OUT.mkdir(parents=True, exist_ok=True)
    panels, coverage, rows, files = {}, {}, [], []
    for dose in ('dose10','dose1'):
        panels[dose], coverage[dose] = load(ROOT/(dose+'.npz'))
    high = panels['dose10']
    for day in np.unique(high['day']):
        train = select(high, high['day']!=day)
        for start in (20, 2):
            edges = plan(model, train, start)
            for dose, panel in panels.items():
                test = select(panel, panel['day']==day)
                stem = OUT/f'{dose}_day{day}_start{start}'
                origin = lag(test['y'], start).copy()
                pred, trace, cut = blind(model, edges, train, start, origin, stem.with_suffix('.pt'))
                observed = lag(test['y'], 22)
                for key, reset in (('refresh',False), ('restart',True)):
                    updated = model.observe(cut, observed, feature_names=NAMES, reset=reset)
                    np.testing.assert_allclose(model.readout(updated).numpy(), observed, atol=1e-12)
                    pred[key] = branch(model, updated, edges[1])
                np.savez_compressed(stem.with_suffix('.npz'), **test, **trace, **pred, start=start,
                                    targets=['level','change'], branches=ARMS, origin=origin)
                files.extend([stem.with_suffix('.pt'), stem.with_suffix('.npz')])
                rows.extend(score(test, pred, dose, day, start))
    table = Path('evidence/ekar_cut.csv')
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        key = '/'.join(str(r[k]) for k in ('dose','prefix_steps','target','method'))
        groups[key].append(r)
    assert all(len(g)==9 for g in groups.values())
    metrics = [k for k in rows[0] if k.endswith('_rmse')]
    macro = {key:{k:float(np.sqrt(np.mean([r[k]**2 for r in g]))) for k in metrics}
             for key,g in groups.items()}
    cuts = sum(p.suffix=='.pt' for p in files)
    assert cuts==12 and len(rows)==720
    files.extend([MODEL, Path(__file__), Path('src/world/paired.py'), table, Path('evidence/ekar-cut.md')])
    files.extend(ROOT/(dose+'.npz') for dose in panels)
    write('evidence/ekar_cut.json', dict(coverage=coverage, macro=macro, paired_days=3,
          cuts_checked=cuts, reverse_and_immutability='passed', sha256={p.name:sha(p) for p in files}))
    print('EKAR', len(rows), 'aggregate rows across three paired days')


if __name__=='__main__':
    run()
