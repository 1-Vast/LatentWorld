"""Post-lock readout attribution; arguments match rank_probe.py. No tuning or model training."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from study import read, panel_features, general_ridge, direct_ridge, metric, dump
from transition import TimeMaps


def project(x, radius):
    norm = x-x.mean(-1, keepdims=True)
    norm /= np.maximum(norm.std(-1, keepdims=True), 1e-8)
    return (1-radius)*x+radius*norm


def shared24(base, x, groups, carry, penalty):
    residual = x-base.a['reference']
    xx = residual[:, :-1].reshape(-1, x.shape[-1])
    yy = residual[:, 1:].reshape(xx.shape)
    weight = np.repeat([1/np.sum(groups == g) for g in groups], x.shape[1]-1)
    weight /= weight.sum()
    cov = xx.T@(weight[:, None]*xx)
    prior = np.sqrt(carry)*np.eye(x.shape[-1])
    return prior+np.linalg.solve(cov+penalty*np.trace(cov)*np.eye(len(cov)),
                                xx.T@(weight[:, None]*(yy-xx@prior)))


def measure(args):
    sys.path.insert(0, str(args.previous.resolve()))
    from model import World
    results = {}
    for study_path in sorted(args.runs.iterdir()):
        if not study_path.is_dir():
            continue
        study = study_path.name
        panel = args.cuomo if study == 'cuomo' else args.source/(study+'.npz')
        raw, groups, names, folds = read(SimpleNamespace(study=study, panel=panel, previous=args.previous))
        for feature_path in sorted(study_path.iterdir()):
            if not feature_path.is_dir():
                continue
            collected, reports = {}, []
            for i, role in enumerate(folds):
                root = feature_path/f'fold{i}'
                locked = json.loads((root/'frozen.json').read_text())
                with np.load(root/'test.npz', allow_pickle=False) as data:
                    q = {k: data[k] for k in data.files}
                base = World.load(root/'base.npz')
                train = role == 'train'
                x, genes = (raw, names) if study == 'cuomo' else panel_features(raw, names, train, feature_path.name)
                assert list(genes) == locked['features']
                j = locked['ridge']
                carry, penalty = (.5, 1.)[j//5], (.01, .08, .4, 2., 10.)[j % 5]
                m48 = general_ridge(base, x[train], groups[train])[j]
                m24 = shared24(base, x[train], groups[train], carry, penalty)
                prob, states = base.initial_state(q['origin'], genes)
                assert np.allclose(prob, q['posterior'], atol=1e-12, rtol=1e-12)
                assert base.c.radius == .7
                refs, radius = base.a['reference'], base.c.radius
                predictions = {}
                # Each calendar candidate is transformed before posterior marginalization.
                for mid in [False, True]:
                    for end in [False, True]:
                        paths = []
                        for s in range(len(states)):
                            middle = refs[s+1]+(q['origin']-refs[s])@m24
                            if mid:
                                middle = project(middle, radius)
                            final = refs[s+2]+(middle-refs[s+1])@m24
                            paths.append(project(final, radius) if end else final)
                        predictions[f'M24x2_mid{int(mid)}_end{int(end)}'] = np.einsum('ns,sng->ng', prob, np.stack(paths))
                for end in [False, True]:
                    paths = [refs[s+2]+(q['origin']-refs[s])@m48 for s in range(len(states))]
                    if end:
                        paths = [project(p, radius) for p in paths]
                    predictions[f'M48_end{int(end)}'] = np.einsum('ns,sng->ng', prob, np.stack(paths))
                with np.load(root/'open.npz', allow_pickle=False) as weights:
                    model = TimeMaps(base, {h: weights[f'map{h}'].copy() for h in [1, 2]},
                                     {h: weights[f'bend{h}'].copy() for h in [1, 2]}, weights['scale'].copy())
                for route in ['open', 'same_direct']:
                    for end in [False, True]:
                        finals = [model.step(model.step(st, 1), 1) if route == 'open' else model.step(st, 2) for st in states]
                        paths = [base.decode(st, radius=radius if end else 0.) for st in finals]
                        predictions[f'{route}_end{int(end)}'] = np.einsum('ns,sng->ng', prob, np.stack(paths))
                replay = {}
                for audited, original in [('M48_end0', 'ridge'), ('open_end1', 'open'), ('same_direct_end1', 'same_direct')]:
                    difference = float(np.max(np.abs(predictions[audited]-q[original])))
                    replay[original] = difference
                    assert difference < 1e-10, (root, original, difference)
                scores = {name: metric(pred, q) for name, pred in predictions.items()}
                for name, score in scores.items():
                    dest = collected.setdefault(name, {})
                    assert not set(dest) & set(score['by_group']), 'Repeated outer-test biological group'
                    dest.update(score['by_group'])
                export = root/'readout_probe.npz'
                np.savez_compressed(export, truth=q['truth'], groups=q['groups'], actual=q['actual'], **predictions)
                reports.append({'fold': i, 'ridge_index': j, 'carry48': carry, 'relative_penalty': penalty,
                                'full_replay_max_error': replay, 'metrics': scores, 'predictions': str(export)})
            results[study+'/'+feature_path.name] = {
                'metrics': {name: {'macro': float(np.mean(list(by.values()))), 'by_group': by} for name, by in collected.items()},
                'folds': reports}
    dump(args.out, {'status': 'post-lock attribution only; no selection or acceptance replacement',
                    'readout': '0.7 projection is applied within each calendar candidate before posterior averaging',
                    'ridge_full_replay': 'M48_end0 (original ridge uses no readout projection)',
                    'main_full_replay': 'open_end1 and same_direct_end1 (original main model uses terminal projection only)',
                    'studies': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['runs', 'source', 'cuomo', 'previous', 'out']:
        parser.add_argument('--'+key, type=Path, required=True)
    measure(parser.parse_args())
