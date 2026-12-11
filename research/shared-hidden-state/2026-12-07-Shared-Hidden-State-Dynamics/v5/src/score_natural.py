"""Independently aggregate saved per-edge errors, and reconcile raw predictions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def summarize(run, out):
    rows = [json.loads(line) for line in (run / 'per_edge.jsonl').read_text().splitlines()]
    with np.load(run / 'predictions.npz', allow_pickle=False) as archive:
        position = {int(edge): i for i, edge in enumerate(archive['edge'])}
        panels = archive['observe']
        assert len(position) == len(archive['edge'])
        assert panels.ndim == 2 and panels.any(axis=1).all()
        targets = {'absolute': archive['measured'], 'disjoint_delta': archive['displacement']}
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['seed'], row['fraction'], row['transition'], row['task'], row['role']].append(row)
        summary = []
        max_error = 0
        max_scaled_error = 0
        risk_error = 0
        swap_groups = 0
        for (seed, fraction, transition, task, role), items in sorted(grouped.items()):
            ix = [position[item['edge']] for item in items]
            assert len(ix) == len(set(ix))
            keys = [(r['culture'], r['trajectory']) for r in items]
            counts = Counter(keys)
            within_culture = Counter(culture for culture, _ in counts)
            w = np.array([1 / (counts[c, t] * within_culture[c]) for c, t in keys])
            names = items[0]['errors'].keys()
            values = {}
            prefix = f'{seed}/{fraction}/{transition}/{task}'
            mask = panels[ix]
            target = targets[task][ix]
            common = archive[f'{prefix}/common'][ix].astype(float)
            residual = target - common
            for name in names:
                logged = np.array([r['errors'][name] for r in items])
                assert np.isfinite(logged).all()
                values[name] = float(np.average(logged, weights=w))
                key = f'{prefix}/{name}'
                if name == 'swapped' and key not in archive:
                    continue
                if name == 'swapped':
                    stored = archive[key]
                    assert stored.shape[0] == 20
                    pred = stored[:, ix].astype(float)
                    rerun = (np.where(mask, (pred - target) ** 2, 0).sum(-1) / mask.sum(-1)).mean(0)
                    swap_groups += 1
                else:
                    pred = archive[key][ix].astype(float)
                    rerun = np.where(mask, (pred - target) ** 2, 0).sum(1) / mask.sum(1)
                if name in ('observed', 'predicted', 'rollout'):
                    correction = pred - common
                    for metric, product in (('energy', correction ** 2), ('alignment', correction * residual)):
                        computed = np.where(mask, product, 0).sum(1) / mask.sum(1)
                        saved = np.array([r[f'{name}_{metric}'] for r in items])
                        assert np.isfinite(computed).all() and np.isfinite(saved).all()
                        risk_error = max(risk_error, float((abs(computed - saved) / (1 + abs(saved))).max()))
                assert np.isfinite(rerun).all()
                difference = np.abs(rerun - logged)
                max_error = max(max_error, float(difference.max()))
                max_scaled_error = max(max_scaled_error, float((difference / (1 + logged)).max()))
            components = Counter(r['component'] for r in items)
            energy = {name: float(np.average([r[f'{name}_energy'] for r in items], weights=w))
                      for name in ('observed', 'predicted', 'rollout')}
            alignment = {name: float(np.average([r[f'{name}_alignment'] for r in items], weights=w))
                         for name in ('observed', 'predicted', 'rollout')}
            summary.append(dict(seed=seed, fraction=fraction, transition=transition, task=task, role=role,
                                n_train=items[0]['n_train'], n_eval=len(items), components=dict(components),
                                mse=values, energy=energy, alignment=alignment))
        assert max_scaled_error < 1e-6, (max_error, max_scaled_error)
        assert risk_error < 1e-6, risk_error
        out.write_text(json.dumps(dict(max_rescore_error=max_error, max_scaled_error=max_scaled_error,
                                       max_scaled_risk_error=risk_error, swap_groups=swap_groups,
                                       summary=summary), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    summarize(args.run, args.out)


