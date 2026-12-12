"""Produce blind forecasts, then a separate observation refresh. Persist full arrays remotely."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from controls import alternatives, coefficients
from memory import MemoryTransition, support
from panels import load, split_support
from sources import TRAIN, EXTERNAL, write, sha
from training import read_models, gains, SEEDS


def context(p, cols, sets):
    mean, features, pooled, local = [], [], [], []
    for i, (a, b) in enumerate(zip(cols, cols[1:])):
        r = sets[i]
        left = p.x[r, a]
        right = p.x[r, b]
        murows = np.union1d(sets[max(0, i-1)], r)
        mean.append(p.x[murows, a].mean(0))
        delta = (p.time[r, b]-p.time[r, a]).mean()
        features.append(support(left, right, delta))
        u, v = coefficients(left-left.mean(0), right-right.mean(0))
        pooled.append(u)
        local.append(v)
    mean.append(right.mean(0))
    return np.stack(mean), torch.from_numpy(np.stack(features)), np.array(pooled), np.stack(local)


def exchange(x, group, donor):
    """Diagnostic only. Exchange with other donors in the same held condition."""
    out = np.empty_like(x)
    for j, unit in enumerate(donor):
        options = np.flatnonzero((group == group[j]) & (donor != unit))
        out[j] = x[options[j % len(options)]] if len(options) else np.nan
    return out


def net_coefficients(models, features):
    return {kind: [(a.double().numpy(), c.double().numpy())
                   for m in nets for a, c in [gains(m, features, kind)]]
            for kind, nets in models.items() if not kind.startswith('direct')}


def propagate(x, a, c):
    state = (x, x)
    history = []
    for gain, gate in zip(a, c):
        state = MemoryTransition.advance(state, gain, gate)
        history.append(state)
    return history


def blind(x, coeff, features, models, pooled, local):
    result = dict(stage=np.zeros_like(x), persist=x, pooled=x*np.prod(pooled),
                  shrink=x*np.prod(.75*pooled[:,None]+.25*local, axis=0))
    states = []
    for kind, pairs in coeff.items():
        paths = [propagate(x, a, c) for a, c in pairs]
        result[kind] = np.mean([hist[-1][0] for hist in paths], axis=0)
        if kind == 'memory':
            states = paths
            for seed, hist in zip(SEEDS, paths):
                result[f'seed{seed}'] = hist[-1][0]
            result['folded'] = np.mean([x*np.prod(a, 0) for a, c in pairs], 0)
            result['fixed_half'] = np.mean([propagate(x, a, np.full_like(c, .5**.5))[-1][0]
                                            for a, c in pairs], 0)
            result['skip'] = np.mean([x*a[-1] for a, c in pairs], 0)
    if len(features) == 2:
        h = torch.cat(tuple(features), 1)
        result['direct'] = np.mean([x*net(h).numpy()[:,0] for net in models['direct']], 0)
        result['half_pooled'] = x*(.5+.5*pooled[0])*pooled[1]
        result['skip_pooled'] = x*pooled[1]
    return result, states


def measured(x, cut, coeff, features, models, states, swap):
    """Pass the measured coordinate to the local readout, or reset the entire state."""
    keep, reset, wrong, wrong_blind, wrong_state = [], [], [], [], []
    for (a,c), hist in zip(coeff['memory'], states):
        v, h = hist[0]
        hs = swap(h)
        for seq, current, memory in ((keep, cut, h), (reset, cut, cut), (wrong, cut, hs),
                                     (wrong_blind, v, hs), (wrong_state, swap(v), hs)):
            seq.append(MemoryTransition.advance((current, memory), a[1], c[1])[0])
    f = torch.cat(tuple(features), 1)
    direct = [x*w[:,0]+cut*w[:,1] for net in models['direct_cut'] for w in [net(f).numpy()]]
    return {k: np.mean(v, axis=0) for k,v in dict(refresh=keep, reset=reset, swap_history=wrong,
            swap_h_blind=wrong_blind, swap_state=wrong_state, direct_cut=direct).items()}


def run_panel(p, series, mode, variant, models, folder):
    steps, stride = {'paired':(2,1), 'disjoint':(2,1), 'long3':(3,1), 'long4':(4,1),
                     'long6':(6,1), 'stride2':(2,2)}[variant]
    data, stats, config = defaultdict(list), [], []
    for fold, cols, tr, te in p.tasks(mode, steps, stride):
        for flip in range(2 if variant=='disjoint' else 1):
            sets = split_support(p, tr, flip) if variant=='disjoint' else [tr]*steps
            ref, features, pooled, local = context(p, cols, sets)
            x = p.x[te, cols[0]]-ref[0]
            coeff = net_coefficients(models, features)
            out, states = blind(x, coeff, features, models, pooled, local)
            assert all(u.shape == x.shape and np.isfinite(u).all() for u in out.values())
            # Store already computed states. Future data are absent from blind().
            data['trajectory'].append(np.stack(states, axis=3).transpose(2,0,1,3,4))
            data['gates'].append(np.asarray(coeff['memory'],dtype='float32')[None])
            data['reference'].append(ref[None])
            data['features'].append(features.numpy()[None])
            data['initial'].append(x)
            data['task'].append(np.full(len(x),len(config)))
            data['unit'].append(p.who[te])
            data['group'].append(p.group[te] if p.name in TRAIN else p.who[te])
            data['hours'].append(p.time[te,cols[-1]]-p.time[te,cols[0]])
            data['block'].append(p.block[te])
            data['row'].append(te)
            data['window'].append(np.full(len(x),cols[0]))
            # Measured update and held exchange are separate from the blind path.
            mid = p.x[te, cols[1]] - ref[1]
            common = p.group[te] if p.name in TRAIN else np.zeros(len(te))
            if steps == 2:
                out.update(measured(x, mid, coeff, features, models, states,
                                    lambda x: exchange(x, common, p.who[te])))
            chosen = []
            if variant != 'disjoint':
                extra, chosen = alternatives(p.x[tr][:,cols]-ref, p.block[tr], x,
                                             mid if steps == 2 else None)
                out.update(extra)
            config.append(dict(fold=fold, cols=cols.tolist(), supports=[a.tolist() for a in sets],
                               selection=chosen))
            data['target'].append(p.x[te, cols[-1]])
            data['truth_mid'].append(p.x[te, cols[1]])
            data['mid'].append(np.mean([h[0][0] for h in states],0)+ref[1])
            data['base_mid'].append(np.broadcast_to(ref[1], x.shape))
            for k,v in out.items():
                data['y_'+k].append(v+ref[-1])
            stats.append([len(x), pooled[0], pooled[-1], np.mean([c for a,c in coeff['memory']]),
                          np.mean([a for a,c in coeff['memory']])])
    if not config:
        return
    tag = f'{p.name}-{series}-{variant}'
    write(folder/(tag+'.json'),config)
    store = {k: np.concatenate(v) for k,v in data.items()}
    np.savez(folder/(tag+'.npz'), **store, stats=stats)
    print(tag, len(store['target']), len(config), flush=True)


@torch.no_grad()
def main(mode, folder, variants):
    torch.set_num_threads(1)
    models = read_models()
    folder.mkdir(exist_ok=False, parents=True)
    for name in (EXTERNAL if mode=='transfer' else TRAIN):
        for series, p in enumerate(load(name)):
            for variant in variants:
                run_panel(p, series, mode, variant, models, folder)
    paths = sorted(folder.glob('*'))
    (folder/'sealed.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in paths))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('val','test','transfer'))
    parser.add_argument('folder', type=Path)
    parser.add_argument('--variants', nargs='+', default=['paired','disjoint','long3','long4','long6','stride2'])
    args = parser.parse_args()
    main(args.mode, args.folder, args.variants)
