"""Replay B from sealed A gates and fresh support rows, without model or scorer imports."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from panels import load
from sources import INPUTS, TRAIN, sha, write


E = Path('evidence')
SEEDS = (61, 419, 2053)


def manifest(path):
    rows = [s.split('  ', 1) for s in path.read_text().splitlines() if s]
    result = {name: digest for digest, name in rows}
    assert len(result) == len(rows) > 0
    return result


def seal(folder):
    files = manifest(folder/'sealed.sha256')
    assert set(files) == {p.name for p in folder.iterdir() if p.name != 'sealed.sha256'}
    for name, digest in files.items():
        assert sha(folder/name) == digest, name
    return set(files)


def check(errors, key, actual, expected, tol=1e-9):
    assert np.shape(actual) == np.shape(expected), key
    peak = float(np.max(np.abs(actual-expected)))
    assert np.isfinite(peak) and peak <= tol, (key, peak, tol)
    errors[key] = max(errors.get(key, 0.), peak)


class Edge:
    """Solve the Gaussian kernel system with each query as a right-hand side."""
    def __init__(self, left, right):
        self.x, self.y = [z-z.mean(0) for z in (left.astype(float), right.astype(float))]
        var = self.x.var(0)
        self.scale = np.sqrt((var + .05*var.mean() + 1e-12)*len(var))
        self.keys = self.x/self.scale
        self.factor = cho_factor(self.kernel(self.x) + .5*np.eye(len(left)))

    def kernel(self, u):
        return np.exp(-.5*cdist(u/self.scale, self.keys, 'sqeuclidean'))

    def weights(self, u):
        return cho_solve(self.factor, self.kernel(u).T).T

    def direct(self, u, a):
        return a*u + self.weights(u) @ (self.y-a*self.x)


def replay(x, edges, a, c, saved, errors):
    # Propagate the gap h-v independently of the original two-channel implementation.
    v = local = history = folded = x
    gap = np.zeros_like(x)
    for j, edge in enumerate(edges):
        gain, carry = a[j], c[j]
        b = gain + (1-gain)*carry
        u = v + carry*gap
        w = edge.weights(u)
        residual = u-w@edge.x
        v = w@edge.y + gain*residual
        gap = (1-carry)*b*gap + (1-gain)*carry*residual
        check(errors, 'v', saved[:,j,0], v)
        check(errors, 'h', saved[:,j,1], v+gap)
        local = edge.direct(local + carry*(history-local), gain)
        history = b*history
        folded = edge.direct(folded, gain)
        if j == 0:
            check(errors, 'first_write_identity', local, v)
            mid, h = v, v+gap
    pred = dict(memory=v, first_only=local, folded=folded, mid=mid)
    if len(edges) == 2:
        gain = a[0]+(1-a[0])*c[0]*c[1]
        check(errors, 'elimination', edges[1].direct(edges[0].direct(x,gain),a[1]), v)
        prior = gain*a[1]
        pseudo = edges[1].direct(edges[0].y, a[1])
        pred['feature_direct'] = prior*x + edges[0].weights(x)@(pseudo-prior*edges[0].x)
    return pred, h


def verify_file(path, panel, bdir, ddir, errors, scores):
    cfgs = json.loads(path.with_suffix('.json').read_text())
    with np.load(path, allow_pickle=False) as base, np.load(bdir/path.name, allow_pickle=False) as b, \
            np.load(ddir/path.name, allow_pickle=False) as d:
        common = ('task','row','unit','group','block','window','target','truth_mid')
        data = {k:base[k] for k in (*common,'gates','reference','initial')}
        for k in common:
            assert np.array_equal(data[k], b[k]) and np.array_equal(data[k], d[k]), k
        out = {k:b[k] for k in ('trajectory','mid','y_memory','y_first_only','y_folded',
               'y_refresh','y_reset','y_feature_direct','y_same_prior') if k in b}
        check(errors, 'D_B', d['y_B'], out['y_memory'])
        check(errors, 'diagonal', b['y_diagonal'], base['y_memory'], 0.)
    tasks = data['task']
    assert set(tasks) == set(range(len(cfgs))) and len(data['gates']) == len(cfgs)
    steps = len(cfgs[0]['cols'])-1
    assert out['trajectory'].shape == (len(tasks), steps, 2, len(SEEDS), panel.x.shape[-1])
    block = panel.block
    for j, cfg in enumerate(cfgs):
        mask = tasks == j
        te, cols = data['row'][mask], cfg['cols']
        ids = [np.asarray(t, int) for t in cfg['supports']]
        tr = np.concatenate(ids)
        assert len(ids) == steps == len(cols)-1 and not set(block[tr]) & set(block[te])
        paired = all(np.array_equal(t, ids[0]) for t in ids)
        assert paired == (not path.stem.endswith('-disjoint'))
        if not paired:
            assert steps == 2 and set(block[ids[0]]).isdisjoint(block[ids[1]])
        centers = [np.sort(ids[0])] + [np.union1d(l,r) for l,r in zip(ids, ids[1:])] + [ids[-1]]
        ref = data['reference'][j]
        check(errors, 'reference', ref, np.stack([panel.x[t,k].mean(0) for t,k in zip(centers,cols)]), 0.)
        x = panel.x[te,cols[0]]-ref[0]
        check(errors, 'initial', data['initial'][mask], x, 0.)
        edges = [Edge(panel.x[t,l], panel.x[t,r]) for t,l,r in zip(ids,cols,cols[1:])]
        gates = data['gates'][j].astype(float)
        assert gates.shape == (len(SEEDS), 2, steps, x.shape[1])
        saved = out['trajectory'][mask]
        runs = [replay(x, edges, a, c, saved[:,:,:,i], errors) for i,(a,c) in enumerate(gates)]
        pred = {k:np.mean([s[k] for s,h in runs],0) for k in runs[0][0]}
        if steps == 2 and paired:
            prior = np.mean([a[1]*(a[0]+(1-a[0])*c[0]*c[1]) for a,c in gates],0)
            pred['same_prior'] = Edge(panel.x[ids[0],cols[0]],panel.x[ids[0],cols[-1]]).direct(x,prior)
        assert ('y_same_prior' in out) == (steps == 2 and paired)
        mid, target = panel.x[te,cols[1]], panel.x[te,cols[-1]]
        check(errors, 'truth_mid', data['truth_mid'][mask], mid, 0.)
        check(errors, 'target', data['target'][mask], target, 0.)
        if steps == 2:
            obs = mid-ref[1]
            pred['refresh'] = np.mean([edges[1].direct(obs+c[1]*(h-obs),a[1])
                                       for (a,c),(_,h) in zip(gates,runs)],0)
            pred['reset'] = np.mean([edges[1].direct(obs,a[1]) for a,c in gates],0)
        group = panel.group[te] if panel.name in TRAIN else panel.who[te]
        centers = group if panel.name in TRAIN else np.zeros(len(te))
        for key, value in pred.items():
            y = value+ref[1 if key=='mid' else -1]
            check(errors, key, out['mid' if key=='mid' else 'y_'+key][mask], y)
            err = y-(mid if key=='mid' else target)
            dev = np.full_like(err,np.nan)
            for label in np.unique(centers):
                take = centers == label
                if take.sum() > 1:
                    dev[take] = err[take]-err[take].mean(0)
            mse = np.stack([(err**2).mean(1),(dev**2).mean(1)],1)
            for g,u,row in zip(group,panel.who[te],mse):
                scores[key][g,u].append(row)
    diff = out['y_memory']-out['y_first_only']
    return dict(tasks=len(cfgs), windows=len(tasks), seed_steps=len(tasks)*steps*len(SEEDS),
                endpoint_write_rms=float(np.sqrt(np.mean(diff**2))))


def run(base, bdir, ddir, tag):
    assert seal(base) == seal(bdir) == seal(ddir)
    locked = {}
    for file in ('grid','validation','development_c'):
        locked.update(manifest(E/(file+'.sha256')))
    scripts = ('grid.py','reconstruction.py','forecast.py','score.py','evaluate_context.py')
    for key in scripts:
        assert sha(Path(key)) == locked[key], key
    grid = json.loads((E/'grid.json').read_text())
    assert grid['eligible'] and all(grid['lock'][k]['kernel']==['rbf',.5]
                                    for k in ('shared','first_only','folded'))
    raw = manifest(E/'inputs.sha256')
    checked, errors = {}, {}
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    prev = None
    for path in sorted(base.glob('*.npz')):
        study, series, condition = path.stem.split('-')
        if prev != study:
            assert sha(INPUTS[study]) == raw[str(INPUTS[study])]
            panels, prev = load(study), study
        checked[path.stem] = verify_file(path, panels[int(series)], bdir, ddir,
                                         errors, scores[study,condition])
    table = E/f'b{tag}.csv'
    with table.open(newline='') as f:
        published = {(r['study'],r['condition'],r['method']):r for r in csv.DictReader(f)}
    assert set(scores) == {(s,v) for s,v,k in published if k=='memory'}
    for (study,condition), methods in scores.items():
        for key, records in methods.items():
            row = published[study,condition,key]
            assert int(row['n_rows']) == sum(map(len,records.values()))
            assert int(row['n_people']) == len({u for g,u in records})
            for i,field in enumerate(('rmse','centered')):
                pools = defaultdict(list)
                for (g,u), values in records.items():
                    a = np.asarray(values)[:,i]
                    if np.isfinite(a).any():
                        pools[g].append(np.nanmean(a))
                if pools:
                    val = np.sqrt(np.mean([np.mean(v) for v in pools.values()]))
                    check(errors, field, val, float(row[field]))
                else:
                    assert i == 1 and not row[field]
    write(E/f'{tag}_context_verified.json', dict(passed=True, tag=tag, seeds=SEEDS,
          source=sha(Path(__file__)), grid=sha(E/'grid.json'), scores=sha(table),
          seals={k:sha(d/'sealed.sha256') for k,d in zip('ABD',(base,bdir,ddir))},
          scripts={k:sha(Path(k)) for k in (*scripts,'evaluate.py','calibrate.py')},
          checked=checked, max_absolute_errors=errors,
          scope='B from sealed A gates, observed support pairs and Gaussian Cholesky solves. '
                'All seed histories, D control, writes, elimination, refresh and grouped scores.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for folder in ('base','bdir','ddir'):
        parser.add_argument(folder,type=Path)
    parser.add_argument('tag',choices=('dev','test','transfer'))
    run(**vars(parser.parse_args()))
