"""Independent float64 audit of H on the original complete paired two-step tasks."""
from collections import defaultdict
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

from moment_eval import data
from sources import BLOOD, EXTERNAL, TRAIN, sha, write


BASES = ('direct', 'memoryless', 'point', 'reset')
ROOT = Path('studies')
PEAK = defaultdict(float)


def check(key, actual, expected):
    diff = float(np.max(np.abs(actual-expected)))
    if not np.isfinite(diff) or diff > 5e-9*max(1., np.max(np.abs(expected))):
        raise ValueError((key, diff))
    PEAK[key] = max(PEAK[key], diff)


def distance(x, y, scale):
    a, b = x/np.sqrt(scale), y/np.sqrt(scale)
    return np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)-2*(a@b.T), 0.)


class Match:
    """Solve for row weights using the queries as right-hand sides."""
    def __init__(self, x):
        self.x = x
        var = (x*x).mean(0)
        self.l = x.shape[1]*(var+.05*var.mean()+1e-12)
        self.dist = distance(x, x, self.l)
        self.system = np.exp(-.5*self.dist)+.5*np.eye(len(x))

    def kernel(self, v, p=0.):
        return np.exp(-.5*(distance(v, self.x, self.l+p)+np.log1p(p/self.l).sum()))

    def rows(self, v, p=0.):
        return np.linalg.solve(self.system, self.kernel(v, p).T).T

    def moments(self, v, p, residual):
        # Factor the integrated kernel product into two query terms and a
        # single support-only matrix. No query by support by axis array.
        coef = np.linalg.solve(self.system, residual)
        k = self.kernel(v, p)
        mean = k@coef
        grad = (k@(self.x*coef)-v*mean)/(self.l+p)
        wide = self.l+2*p
        pair = np.exp(-.25*(self.dist-distance(self.x, self.x, wide)))
        rows = np.exp(-.5*distance(v, self.x, wide)-.25*np.log1p(2*p/self.l).sum())
        second = []
        for row in rows:
            a = row[:, None]*coef
            second.append((a*(pair@a)).sum(0))
        return grad, np.maximum(np.stack(second)-mean**2, 0.)


def replay(x, m, y, q, observed):
    # Assemble one common covariance in chronological order. Solve via scalar
    # Schur complements, without calling the fitted edge or its prediction code.
    z = (x, m, y)
    n = len(x)-1
    raw = np.array([[(a*b).sum(0)/n for b in z] for a in z])
    pool = raw.mean(-1)
    cov = (n*raw+12*pool[:, :, None])/(n+12)
    for j in range(3):
        cov[j, j] += max(.01*pool[j, j], 1e-12)
    xx, xm, xy = cov[0]
    mm, my, yy = cov[1, 1], cov[1, 2], cov[2, 2]
    a1, direct, simple, reverse = xm/xx, xy/xx, my/mm, xm/mm
    p1, pd = mm-a1*xm, yy-direct*xy
    a2, b2 = (my-a1*xy)/p1, (xy*mm-xm*my)/(xx*mm-xm*xm)
    n2 = yy-a2*my-b2*xy
    check('linear_mean', a2*a1+b2, direct)
    check('linear_variance', a2*a2*p1+n2, pd)
    check('reverse_slope', a2+b2*reverse, simple)
    r1, r2, rd = m-a1*x, y-a2*m-b2*x, y-direct*x
    check('support_innovation', a2*r1+r2, rd)
    first, last = Match(x), Match(m)
    w1 = first.rows(q)
    v = a1*q+w1@r1
    w2, wp = last.rows(v, p1), last.rows(v)
    full = a2*v+b2*q+w2@r2
    straight = direct*q+w1@rd
    point = a2*v+b2*q+wp@r2
    check('blind_minus_direct', full-straight, (w2-w1)@r2)
    check('blind_minus_point', full-point, (w2-wp)@r2)
    plain = y-simple*m
    no_history = simple*v+w2@plain
    def increment(current, weights):
        return b2*(q-reverse*current-weights@(x-reverse*m))
    check('blind_history', full-no_history, increment(v, w2))
    wo = last.rows(observed)
    refresh, reset = a2*observed+b2*q+wo@r2, simple*observed+wo@plain
    check('observed_history', refresh-reset, increment(observed, wo))
    grad, var = last.moments(v, p1, r2)
    grad0, var0 = last.moments(v, p1, plain)
    p2 = pd+var+2*a2*p1*grad
    p0 = yy-simple*my+simple**2*p1+var0+2*simple*p1*grad0
    zero = np.zeros_like(q)
    step1 = np.stack((v, q, p1+zero, zero, zero), 1)
    step2 = np.stack((full, (v+q)/2, p2, (a2+grad)*p1/2, p1/4+zero), 1)
    means = dict(memory=full, direct=straight, memoryless=no_history, point=point,
                 linear=direct*q, lag=full, history_off=full-b2*q, refresh=refresh, reset=reset)
    variances = dict(memory=p2, memoryless=p0, direct=pd, point=pd, linear=pd)
    return means, variances, np.stack([step1, step2], 1)


def audit(path, registry, panel, role, groups):
    configs = json.loads(registry.read_text())
    keys = ('row', 'task', 'unit', 'group', 'target', 'truth_mid', 'mid', 'trajectory')
    with np.load(path, allow_pickle=False) as file:
        saved = {k:file[k] for k in file if k in keys or k.startswith('variance_') or
                 k in ('y_'+s for s in (*BASES, 'memory', 'refresh', 'linear', 'lag', 'history_off'))}
    block = panel.block
    assert set(saved['task'])==set(range(len(configs)))
    for j, cfg in enumerate(configs):
        ix = saved['task']==j
        te = saved['row'][ix]
        tr, tr2 = map(np.asarray, cfg['supports'])
        assert np.array_equal(tr, tr2) and len(np.unique(tr))==len(tr)
        assert not set(block[tr]) & set(block[te])
        if role!='transfer':
            assert (panel.split[tr]=='train').all()
            assert (panel.split[te]==('val' if role=='dev' else 'test')).all()
        else:
            assert not set(panel.split[tr]) & set(panel.split[te])
        a, b, c = cfg['cols']
        raw = [panel.x[tr, t] for t in (a, b, c)]
        mu = [v.mean(0) for v in raw]
        centered = [np.asarray(v-u, float) for v, u in zip(raw, mu)]
        q = np.asarray(panel.x[te, a]-mu[0], float)
        observed = np.asarray(panel.x[te, b]-mu[1], float)
        means, variances, trace = replay(*centered, q, observed)
        check('raw_target', saved['target'][ix], panel.x[te, c])
        check('raw_mid', saved['truth_mid'][ix], panel.x[te, b])
        check('mid', saved['mid'][ix], trace[:, 0, 0]+mu[1])
        check('trajectory', saved['trajectory'][ix], trace)
        for k, v in means.items():
            check('y_'+k, saved['y_'+k][ix], v+mu[2])
        for k, v in variances.items():
            check('variance_'+k, saved['variance_'+k][ix], v)
    # Endpoints enter only these retrospective diagnostics and target checks.
    moments = []
    for base in BASES:
        y0 = saved['y_'+base]
        step = saved['y_refresh' if base=='reset' else 'y_memory']-y0
        residual = saved['target']-y0
        moments.append(np.stack([residual**2, step*residual, step**2], 1).mean(2))
    for g, u, row in zip(saved['group'], saved['unit'], np.stack(moments, 1)):
        groups[g][u].append(row)
    return len(configs), len(saved['row'])


def describe(table):
    out = {}
    for base, (loss, cross, energy) in zip(BASES, table):
        alpha = np.clip(cross/energy, 0., 1.) if energy>0 else 0.
        def gain(t):
            return 100*(1-np.sqrt(max(0., loss-2*t*cross+t*t*energy)/loss))
        out[base] = dict(gain_pct=gain(1.), relative_update=np.sqrt(energy/loss),
                         oracle_alpha=float(alpha), oracle_gain_pct=gain(alpha))
    return out


def verified(folder, suffix):
    seal = dict(line.split('  ', 1)[::-1] for line in (folder/'sealed.sha256').read_text().splitlines())
    paths = sorted(folder.glob('*-paired.'+suffix))
    assert {p.name for p in paths}=={name for name in seal if name.endswith('-paired.'+suffix)}
    assert all(sha(p)==seal[p.name] for p in paths)
    return paths


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    studies, pooled, seals = {}, {}, {}
    tasks = rows = panels = 0
    for role in ('dev', 'test', 'transfer'):
        both = []
        for small in (False, True):
            prefix = role+('/eight' if small else '/wide')
            g, u = [ROOT/(code+('l' if small else '')+role) for code in ('g','u')]
            paths, cfgs = verified(u,'npz'), verified(g,'json')
            assert [p.stem for p in paths] == [p.stem for p in cfgs]
            for folder in (g, u):
                seals[folder.name] = sha(folder/'sealed.sha256')
            buckets = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
            for path, cfg in zip(paths, cfgs):
                name, series, _ = path.stem.split('-')
                panel = data(name, int(series), small, False)
                t, n = audit(path, cfg, panel, role, buckets[name])
                tasks, rows, panels = tasks+t, rows+n, panels+1
            assert set(buckets)==set(EXTERNAL if role=='transfer' else TRAIN)
            families = defaultdict(list)
            for name, groups in buckets.items():
                table = np.mean([np.mean([np.mean(v, 0) for v in units.values()], 0)
                                 for units in groups.values()], 0)
                studies[prefix+'/'+name] = dict(groups=len(groups), comparisons=describe(table))
                families['blood' if name in BLOOD else name].append(table/table[:, :1])
            both.append(np.mean([np.mean(v, 0) for v in families.values()], 0))
            pooled[prefix] = describe(both[-1])
            print(prefix, 'verified', len(paths), flush=True)
        pooled[role+'/both'] = describe(np.mean(both, 0))
    write('evidence/innovation_verified.json', dict(panels=panels, tasks=tasks, rows=rows,
          max_abs=dict(PEAK), studies=studies, normalized_mse_pools=pooled,
          oracle='retrospective convex interpolation only', seals=seals,
          verifier_sha256=sha(Path(__file__)), numpy=np.__version__))


if __name__=='__main__':
    main()
