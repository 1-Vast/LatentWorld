"""Replay the native transition on the frozen strict natural-history windows."""
import json
from pathlib import Path
import sys
from hashlib import sha256

import numpy as np
import torch

from src.tasks.rna_prediction import decoded_rna_mean
from src.world.data import Archive
from src.world.trajectory import advance, load_stepper


@torch.no_grad()
def run(prior, match, out):
    sys.path[:0] = [str(prior / 'code'), str(match)]
    import probe
    from matched_rollout import strict_rows, row_groups, common_by_context

    root = prior / 'evidence'
    split = root / 'split_manifest.json'
    assert probe.digest(split) == '334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17'
    manifest, _, _, clouds, _ = probe.load(split, True)
    lookup = {r['edge_index']: r for r in manifest['edges']}
    predecessor = {(r['role'], r['trajectory_id'], r['target_id']): r for r in lookup.values()}
    with np.load(root / 'development-final/predictions.npz') as dev, np.load(root / 'historical-7/predictions.npz') as hist:
        take = strict_rows(dev, hist)
        rows = [lookup[int(i)] for i in hist['edge'][take]]
        mask = hist['mask'][take]
    first = [predecessor[r['role'], r['trajectory_id'], r['source_id']] for r in rows]
    fit = np.array([r['role'] == 'fit' for r in rows])
    groups = row_groups(rows)
    keys = [(probe.time_key(a), probe.time_key(b)) for a, b in zip(first, rows)]
    vocabulary = sorted({key for key, use in zip(keys, fit) if use})
    schedule = np.array([[key == value for value in vocabulary] for key in keys])
    observed = np.stack([clouds[r['target_id']].mean(0, dtype=float) for r in rows])
    midpoint_bag = np.stack([clouds[r['source_id']][1::2].mean(0, dtype=float) for r in rows])
    origin = np.stack([clouds[r['source_id']][::2].mean(0, dtype=float) for r in first])
    archive = Archive(Path(manifest['source']) / 'edges.npz', 'endpoint')
    checkpoint = root / 'native-baseline/transition.pt'
    model, _, stats = load_stepper(checkpoint, 'cuda')
    model.eval()
    guesses = dict(open=[], restart=[])
    latent = dict(measured=[], predicted=[])

    def state(batch):
        source = batch['source'].copy()
        valid = source['valid']
        keep = valid & ((valid.cumsum(1) % 2) == 1)
        assert keep.any(1).all()
        source['valid'] = keep
        return model.world.initial_state(source)

    for start in range(0, len(rows), 8):
        end = start + 8
        b0 = archive.batch([r['edge_index'] for r in first[start:end]], stats, 'cuda')
        b1 = archive.batch([r['edge_index'] for r in rows[start:end]], stats, 'cuda')
        middle = advance(model, state(b0), b0, 'pretreatment')
        measured = state(b1)
        for name, current in [('measured', measured), ('predicted', middle)]:
            latent[name].append(model.world.state_mean(current).cpu().numpy())
        for arm, current in [('open', middle), ('restart', measured)]:
            terminal = advance(model, current, b1, 'pretreatment')
            guesses[arm].append(stats.inverse(decoded_rna_mean(model.world, terminal)).cpu().numpy())
    guesses = {name: np.concatenate(parts) for name, parts in guesses.items()}
    latent = {name: np.concatenate(parts) for name, parts in latent.items()}
    report = []
    for task in ('absolute', 'disjoint_delta'):
        ref = 0 if task == 'absolute' else midpoint_bag
        target = observed - ref
        common = common_by_context(schedule, fit, target, groups, probe.weights)
        reader = probe.Ridge(np.c_[schedule[fit], latent['measured'][fit]], target[fit],
                             groups[fit], 100, len(vocabulary))
        predictions = {'common': common, 'persistence': origin - ref,
                       **{k: x - ref for k, x in guesses.items()},
                       **{f'{k}_reader': reader(np.c_[schedule, x]) for k, x in latent.items()}}
        mse = {k: probe.mean_losses(x, target, mask) for k, x in predictions.items()}
        for role in ('development', 'historical_dev'):
            use = np.array([r['role'] == role for r in rows])
            metrics = {k: float(np.average(value[use], weights=probe.weights(groups[use]))) ** .5
                       for k, value in mse.items()}
            assert all(np.isfinite(x) for x in metrics.values())
            report.append(dict(role=role, task=task, windows=int(use.sum()), rmse=metrics))
    np.savez_compressed(out.with_suffix('.npz'), edge=[r['edge_index'] for r in rows], target=observed,
                        midpoint_reference=midpoint_bag, mask=mask, **guesses)
    out.write_text(json.dumps(dict(checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                                   gpu=torch.cuda.get_device_name(), scores=report), indent=2) + '\n')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
