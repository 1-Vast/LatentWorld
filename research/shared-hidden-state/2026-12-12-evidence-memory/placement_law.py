"""Independent NumPy check of the placement trial. No training or data access."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def _clock(d, arm):
    j = np.arange(21, 31)
    start = np.array([999, 23, 27, 29])[arm]
    age = j - start[:, None]
    c = np.empty((len(d), 10, 6))
    c[:, :, 0] = 1.
    c[:, :, 1] = d[:, None]
    c[:, :, 2] = (j - 20) / 10.
    c[:, :, 3] = age >= 0
    c[:, :, 4] = np.maximum(age + 1, 0) / 8.
    c[:, :, 5] = age == 0
    return c


def forward(kind, W, v, x, d, arm, obs=None, op='base', donor=None, mean=None):
    """Evaluate independent rows in calibrated units, with no implicit refitting.

    W is [out,in] without a bias. The ten columns of y cover blocks 21 to 30.
    T and S also return their original block-22 activation h. Only T reuses h.
    Observation replacement precedes a cut intervention. Any changed cut is
    used for the suffix alone. Inputs and the recorded prefix stay untouched.
    """
    W, v, x, d = (np.asarray(a, dtype=np.float64) for a in (W, v, x, d))
    n = len(x)
    arm = np.asarray(arm)
    if x.shape != (n, 3) or d.shape != (n,) or arm.shape != (n,) or not np.isin(arm, [0, 1, 2, 3]).all():
        raise ValueError('expected x[n,3], d[n] and arm[n] coded 0 through 3')
    widths = {'T': 12, 'S': 12, 'O': 9, 'D': 9, 'Sum': 9, 'Cal': 6, 'R': 11}
    if kind not in widths or v.ndim != 1 or W.shape != (len(v), widths[kind]):
        raise ValueError('unknown model or invalid W, v dimensions')
    if kind in ('T', 'S') and len(v) != 3:
        raise ValueError('T and S require three hidden coordinates')
    if op != 'base' and kind != 'T':
        raise ValueError('only T supports a cut intervention')
    if obs is not None:
        obs = np.asarray(obs, dtype=np.float64)
        if kind not in ('T', 'R') or obs.shape != (n, 2):
            raise ValueError('measured restart requires T or R and obs[n,2]')
    elif kind == 'R':
        raise ValueError('R requires measured blocks 21 and 22')

    c = _clock(d, arm.astype(np.intp))
    if kind in ('D', 'Sum', 'Cal', 'R'):
        # All horizon outputs are computed at once. Sum has no feedback.
        logits = c @ W[:, -6:].T
        if kind == 'Cal':
            return {'y': np.tanh(logits) @ v}
        fixed = np.column_stack((x, obs)) if kind == 'R' else x
        logits += (fixed @ W[:, :-6].T)[:, None]
        delta = np.tanh(logits) @ v
        if kind == 'R':
            return {'y': np.column_stack((obs, obs[:, 1:] + delta[:, 2:]))}
        if kind == 'Sum':
            delta = delta.cumsum(axis=1)
        return {'y': x[:, 2:] + delta}

    o, h = x, np.zeros_like(x)
    y = np.empty((n, 10))
    result = {'y': y}
    for t, clock in enumerate(c.transpose(1, 0, 2)):
        if kind == 'O':
            inputs = (o, clock)
        else:
            inputs = (o, h if kind == 'T' else x, clock)
        h = np.tanh(np.column_stack(inputs) @ W.T)
        y[:, t] = o[:, 2] + h @ v
        o = np.column_stack((o[:, 1:], y[:, t]))
        if t != 1:
            continue
        if kind in ('T', 'S'):
            result['h'] = h.copy()
        if obs is not None:
            y[:, :2] = obs
            o[:, 1:] = obs
        if op == 'clear':
            h = np.zeros_like(h)
        elif op == 'typical':
            h = np.asarray(mean, dtype=np.float64)
            if h.shape != (n, 3):
                raise ValueError('typical requires a supplied training mean per row')
        elif op in ('swap_h', 'swap_vis', 'swap_all'):
            k = np.asarray(donor)
            if k.shape != (n,) or k.dtype.kind not in 'iu' or np.any((k < 0) | (k >= n)):
                raise ValueError('expected one valid batch index per recipient')
            if op in ('swap_h', 'swap_all'):
                h = h[k]
            if op == 'swap_all':
                o = o[k]
            elif op == 'swap_vis':
                o[:, 1:] = o[:, :1] + (o[:, 1:] - o[:, :1])[k]
        elif op != 'base':
            raise ValueError('unknown T cut intervention')
    return result


def run():
    """Synthetic identities. This tests the reference, not a training pipeline."""
    errors = {}

    def same(label, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0., atol=2.e-12, equal_nan=False)
        errors[label] = max(errors.get(label, 0.), float(np.max(np.abs(actual - expected))))

    rng = np.random.default_rng(617)
    x, obs = rng.normal(size=(7, 3)), rng.normal(size=(7, 2))
    d, arm = np.full(7, .3), np.zeros(7, dtype=int)
    batch = np.tile(np.arange(7), 4)
    plans = np.repeat(np.arange(4), 7)
    order = np.r_[rng.permutation(28), 0, 23]
    for a, cut in enumerate((10, 2, 6, 8)):
        duration = np.maximum(np.arange(1, 11) - cut, 0)
        clocks = _clock(np.array([.3]), np.array([a]))[0]
        same('clock', clocks, np.column_stack((np.ones(10), np.full(10, .3), np.arange(1, 11)/10,
                                               duration > 0, duration/8, duration == 1)))
    for kind, width, inputs in [('T', 3, 12), ('O', 4, 9), ('S', 3, 12), ('D', 4, 9),
                                ('Sum', 4, 9), ('R', 3, 11), ('Cal', 5, 6)]:
        W, v = rng.normal(scale=.3, size=(width, inputs)), rng.normal(scale=.3, size=width)

        def menu(rows, codes):
            seen = obs[rows] if kind == 'R' else None
            return forward(kind, W, v, x[rows], d[rows], codes, seen)

        full = menu(batch, plans)
        reordered = menu(batch[order], plans[order])
        alone = menu(batch[-1:], plans[-1:])
        for name, values in full.items():
            same('menu_order_and_duplicates', reordered[name], values[order])
            same('single_arm', menu(np.arange(7), arm)[name], values[:7])
            same('single_row', alone[name], values[-1:])
        Y = full['y'].reshape(4, 7, 10)
        for a, length in [(1, 2), (2, 6), (3, 8)]:
            same('shared_prefix', Y[a, :, :length], Y[0, :, :length])
            if 'h' in full:
                same('cut_history', full['h'][a*7:a*7+7], full['h'][:7])
        if kind == 'Sum':
            direct = forward('D', W, v, x[batch], d[batch], plans)['y']
            origin = x[batch, 2:]
            same('sum_compiled', full['y'], origin + (direct-origin) @ np.triu(np.ones((10, 10))))
        if kind == 'Cal':
            same('no_origin', forward(kind, W, v, x+100., d, arm)['y'], Y[0])
        if kind == 'R':
            same('restart_prefix', Y[0, :, :2], obs)
            z = np.column_stack((x, obs, np.ones(7), d, np.ones(7), np.zeros((7, 3))))
            same('restart_direct', Y[0, :, -1], obs[:, 1] + np.tanh(z @ W.T) @ v)

    # With clock-only increments, the observable route is exactly Sum.
    U = rng.normal(size=(2, 9))
    U[:, :3] = 0.
    f = rng.normal(size=2)
    q = (U, f, x[batch], d[batch], plans)
    same('observable_sum', forward('O', *q)['y'], forward('Sum', *q)['y'])

    # An explicit path with a two-step delay. Its first suffix value is
    # b20 + tanh(tanh(tanh(b18))). A single reset delays the next write.
    W = np.zeros((3, 12))
    W[0, 0] = W[1, 3] = W[2, 4] = 1.
    v = np.array([0., 0., 1.])

    def triple(z):
        return np.tanh(np.tanh(np.tanh(z)))

    T = forward('T', W, v, x, d, arm)
    same('delay', T['y'][:, 2], x[:, 2] + triple(x[:, 0]))
    static = forward('S', W, v, x, d, arm)
    same('static', static['y'], x[:, 2:] + np.tanh(x[:, 1:2]) * np.arange(1, 11))
    keep = forward('T', W, v, x, d, arm, obs)
    clear = forward('T', W, v, x, d, arm, obs, 'clear')
    same('observed_prefix', keep['y'][:, :2], obs)
    same('observed_keeps_history', keep['y'][:, 2], obs[:, 1] + triple(x[:, 0]))
    same('original_history', clear['h'], T['h'])
    same('reset_once', clear['y'][:, 4], obs[:, 1] + triple(x[:, 2]))
    k = np.roll(np.arange(7), 1)
    whole = forward('T', W, v, x, d, arm, op='swap_all', donor=k)
    same('retained_prefix', whole['y'][:, :2], T['y'][:, :2])
    same('whole_state', whole['y'][:, 2:], T['y'][k, 2:])
    typical = forward('T', W, v, x, d, arm, op='typical', mean=T['h'][k])
    same('supplied_history', typical['y'][:, 2], x[:, 2] + triple(x[k, 0]))

    # All 42 directed mismatches. Each donor index addresses the first
    # copy of the seven rows. Additive means agree despite factual errors.
    i = np.tile(np.arange(7), 6)
    j = (i + np.repeat(np.arange(1, 7), 7)) % 7
    moved = forward('T', W, v, x[i], d[i], arm[i], op='swap_h', donor=j)
    y = moved['y'][:, 2]
    same('history_only', y, x[i, 2] + triple(x[j, 0]))
    same('additive_mean', y.mean(), T['y'][:, 2].mean())
    rms = float(np.sqrt(np.mean((y - T['y'][i, 2])**2)))
    assert rms > 1.e-3 and len(set(zip(i, j))) == 42

    W[:, :3], W[:, 3:] = np.eye(3), 0.
    v = np.array([.2, -.3, .4])
    own = forward('T', W, v, x, d, arm)['y']
    vis = forward('T', W, v, x, d, arm, op='swap_vis', donor=k)['y']
    cut = np.column_stack((x[:, 2], own[k, :2] - x[k, 2:] + x[:, 2:]))
    same('visible_anchor', vis[:, 2], cut[:, 2] + np.tanh(cut) @ v)
    report = dict(sha256=sha256(Path(__file__).read_bytes()).hexdigest(), synthetic=True,
                  max_abs=errors, ordered_mismatches=len(i), mismatch_rms=rms)
    Path('evidence/placement_law.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    run()
