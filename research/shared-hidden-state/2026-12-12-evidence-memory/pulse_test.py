"""Whole-schedule forecasts for measured U2OS RelA fold change."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


SOURCE = Path("incoming/function/pulses.mat")
DIGEST = "37dbc9f7748bce1379908d2affdbe2f8ad59118ab8cf35bc284028097216cf70"
OUT = Path("studies/pulse")
TIME = np.arange(0, 181, 4)
BIN = np.arange(360)
DECAY = np.exp(-0.5 / (2.0 ** np.arange(1, 9)))
MEMORY = np.exp(-0.5 / 12)
PENALTY = 10.0 ** np.arange(-5, 1)


def read():
    assert sha256(SOURCE.read_bytes()).hexdigest() == DIGEST
    raw = loadmat(SOURCE, simplify_cells=True)["ExpData"]
    # (pulse count, width in half-minute bins, off gap in minutes)
    specs = {"negativeControl": (0, 0, 0), "Continuous": (-1, 360, 0)}
    for name, width in zip(("30sec", "2min", "6min", "15min", "30min"), (1, 4, 12, 30, 60)):
        specs[f"Single_{name}_pulse"] = (1, width, 0)
    for k, label, gaps in [(2, "Two_3min", (5, 10, 15, 20)),
                           (3, "Three_2min", (5, 10, 15)), (4, "Four_90sec", (5,))]:
        for gap in gaps:
            specs[f"{label}_pulses_{gap:02d}min_gap"] = (k, 12 // k, gap)
    assert set(raw) == {"IKK_RelA_" + s for s in specs}
    u = np.zeros((len(specs), len(BIN)))
    y, cells = [], []
    for i, (name, (count, width, gap)) in enumerate(specs.items()):
        for j in range(abs(count)):
            start = j * (width + 2 * gap)
            u[i, start:start + width] = 1
        assert u[i].sum() == abs(count) * width
        fc = np.asarray(raw["IKK_RelA_" + name]["RelA_FC"], dtype=float)
        assert fc.shape[0] == len(TIME) and 12 <= fc.shape[1] <= 28
        assert np.isfinite(fc).all() and (fc[0] == 1).all()
        y.append(fc.mean(axis=1))
        cells.append(fc.shape[1])
    count, _, gap = np.asarray(list(specs.values())).T
    return np.array(list(specs)), count, gap, u, np.stack(y), cells


def designs(u):
    """Direct input convolutions. The last completed bin has lag zero."""
    onset = (np.diff(u, axis=1, prepend=0) > 0).astype(float)
    prior = np.stack([np.convolve(row / 2, np.r_[0, MEMORY ** BIN])[:len(BIN)] for row in u])
    w = np.stack([np.broadcast_to(BIN == 0, u.shape), u / 2, onset, onset * prior], axis=1)
    lag = (2 * TIME[:, None] - BIN - 1)[:, :, None]
    bank = (lag >= 0) * DECAY ** np.maximum(lag, 0)
    hats = (lag >= 0) * np.maximum(1 - np.abs(lag / 16 - np.arange(24)), 0)
    hist = np.einsum("ncb,tbj->ntcj", w, bank).reshape(len(u), len(TIME), -1)
    fir = np.einsum("ncb,tbj->ntcj", w[:, :3], hats).reshape(len(u), len(TIME), -1)
    return dict(history=hist, onset=hist[:, :, :24], linear=hist[:, :, :16], fir=fir), onset


def ridge(x, y):
    a = x[:, 1:].reshape(-1, x.shape[-1])
    b = (y[:, 1:] - 1).ravel()
    scale = np.maximum(np.sqrt(np.mean(a * a, axis=0)), 0.1)
    a = a / scale
    val, vec = np.linalg.eigh(a.T @ a / len(b))
    proj = vec.T @ (a.T @ b / len(b))
    return (vec @ (proj[:, None] / (val[:, None] + PENALTY))) / scale[:, None]


def select(x, y):
    loss = np.zeros(len(PENALTY))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        pred = 1 + x[i] @ ridge(x[keep], y[keep])
        loss += ((pred[1:] - y[i, 1:, None]) ** 2).sum(axis=0)
    j = loss.argmin()
    return ridge(x, y)[:, j], float(PENALTY[j])


def fit(x, y, update):
    beta, penalty, oof = {}, {}, {}
    for key, design in x.items():
        beta[key], penalty[key] = select(design, y)
        if update:
            oof[key] = np.empty_like(y)
            for i in range(len(y)):
                keep = np.arange(len(y)) != i
                b, _ = select(design[keep], y[keep])
                oof[key][i] = 1 + design[i] @ b
    return beta, penalty, oof


def lookups(u, onset, gap, train, test, train_y):
    diff = np.abs(u[test][:, None, :] - u[train][None, :, :])
    dist = np.pad(diff.cumsum(axis=2), ((0, 0), (0, 0), (1, 0)))[:, :, 2 * TIME]
    match = dist == dist.min(axis=1, keepdims=True)
    curves = {"input_nearest": (match * train_y).sum(axis=1) / match.sum(axis=1)}
    repeated = gap[train] > 0
    if repeated.any() and (gap[test] > 0).all():
        ref = train_y[repeated]
        delta = np.abs(gap[test, None] - gap[train][repeated])
        near = delta == delta.min(axis=1, keepdims=True)
        by_gap = (near @ ref) / near.sum(axis=1, keepdims=True)
        starts = np.pad(onset[test].cumsum(axis=1), ((0, 0), (1, 0)))[:, 2 * TIME]
        curves["gap_nearest"] = np.where(starts >= 2, by_gap, ref.mean(axis=0))
    return curves


def advance(state, bins, start):
    q, m, prev = state[:32].reshape(4, 8), state[32], state[33]
    frames = []
    for i, value in enumerate(bins, start):
        rise = float(value > prev)
        q = q * DECAY + np.array([i == 0, value / 2, rise, rise * m])[:, None]
        m, prev = MEMORY * m + value / 2, value
        if (i + 1) % 8 == 0:
            frames.append(q.ravel())
    return np.r_[q.ravel(), m, prev], np.asarray(frames).reshape(-1, 32)


def fork(tag, u, c, b, direct):
    split = 8 * c
    assert (u[:, :split] == u[0, :split]).all()
    state, prefix = advance(np.zeros(34), u[0, :split], 0)
    path = OUT / f"{tag}_cut.npy"
    np.save(path, state)
    frozen = np.load(path)
    frozen.setflags(write=False)

    def run(s, suffix):
        _, rest = advance(s, suffix, split)
        return 1 + np.vstack((np.zeros(32), prefix, rest)) @ b

    suffixes = u[:, split:]
    pred = np.stack([run(frozen, row) for row in suffixes])
    reverse = np.stack([run(frozen, row) for row in suffixes[::-1]])[::-1]
    clear = frozen.copy()
    clear[32] = 0
    reset = np.stack([run(clear, row) for row in suffixes])
    stop = np.broadcast_to(run(frozen, np.zeros(len(BIN) - split)), pred.shape)
    assert np.array_equal(state, frozen) and np.array_equal(pred, reverse)
    for control in (reset, stop):
        assert np.array_equal(control[:, :c + 1], pred[:, :c + 1])
    np.testing.assert_allclose(pred, direct, atol=1e-8, rtol=0)
    return dict(history=pred, clear=reset, stop=stop), float(np.abs(pred - direct).max())


def correction(onsets, d, c):
    elapsed = TIME[c + 1:, None] - BIN[None, :] / 2
    trace = (BIN >= 8 * c) * (elapsed > 0) * np.exp(-elapsed / 24)
    fixed = np.exp(-(TIME[c + 1:] - TIME[c]) / 24)
    shape = (len(onsets), len(fixed))
    return d[:, None, None] * np.stack([np.broadcast_to(fixed, shape), onsets @ trace.T], axis=2)


def update(pred, oof, train_y, train_on, test_on, pooled, c):
    slopes = {}
    for key, fit_y in oof.items():
        x = correction(train_on, train_y[:, c] - fit_y[:, c], c).reshape(-1, 2)
        y = (train_y - fit_y)[:, c + 1:].ravel()
        slopes[key] = np.linalg.solve(x.T @ x + 1e-3 * len(y) * np.eye(2), x.T @ y)
        blind = pred[key]
        assert np.allclose(blind[:, c], blind[0, c], atol=1e-10, rtol=0)
        feat = correction(test_on, pooled - blind[:, c], c)
        for kind, b in (("fixed", [1.0, 0.0]), ("updated", slopes[key])):
            p = blind.copy()
            p[:, c] = pooled
            p[:, c + 1:] += feat @ b
            pred[key + "_" + kind] = p
    return slopes


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def late(y):
    z = y[:, TIME >= 40] - 1
    return (z[:, 1:] + z[:, :-1]).mean(axis=1) / 2


def score(tag, key, p, y, c):
    assert np.isfinite(p).all()
    a, b = late(p), late(y)
    chosen = (a.max() - a <= 1e-10)
    err = p - y
    change = a - b - err[:, c]
    i, j = np.triu_indices(len(a), 1)
    row = dict(menu=tag, method=key, n=len(y), cut_min=int(TIME[c]),
               cut_rmse=rms(err[:, c]), post_rmse=rms(err[:, c + 1:]),
               predicted_late=float(a.mean()), observed_late=float(b.mean()),
               late_rmse=rms(a - b), change_rmse=rms(change),
               contrast_rmse=rms((a - b)[i] - (a - b)[j]) if len(i) else None,
               change_contrast_rmse=rms(change[i] - change[j]) if len(i) else None,
               tied=int(chosen.sum()), regret=float(b.max() - b[chosen].mean()) if len(i) else None)
    return row, chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names, count, gap, u, y, cells = read()
    design, onset = designs(u)
    six = u.sum(axis=1) == 12
    assert six.sum() == 9 and (u[six, 80:] == 0).all()
    report = dict(source=DIGEST, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  cells=dict(zip(names.tolist(), cells)), folds={}, menus={})
    rows = []
    for k in (2, 3, 4, 1, 0):
        fold = f"count{k}" if k else "all_six"
        held = count == k if k else six
        train = ~held
        beta, penalty, oof = fit({s: x[train] for s, x in design.items()}, y[train], k in (2, 3))
        report["folds"][fold] = dict(train=int(train.sum()), held=int(held.sum()), penalty=penalty)
        if not k:
            assert np.max(np.abs(beta["history"][24:])) < 1e-8
        for c in ([1, 2] if oof else [1] if k else [0]):
            test = held & six
            if c == 2:
                test &= gap >= 10
            tag = f"{fold}_t{TIME[c]}"
            assert not (test & train).any()
            pred = {s: 1 + x[test] @ beta[s] for s, x in design.items()}
            branches, delta = fork(tag, u[test], c, beta["history"], pred["history"])
            pred.update(branches)
            pred.update(lookups(u, onset, gap, train, test, y[train]))
            if not k:
                np.testing.assert_allclose(pred["history"], pred["onset"], atol=1e-8, rtol=0)
            shape = pred["history"].shape
            pred["flat"] = np.ones(shape)
            pred["mean"] = np.broadcast_to(y[train].mean(axis=0), shape)
            single = train & six & (count == 1)
            if single.any():
                pred["single6"] = np.broadcast_to(y[single], shape)
            slopes = {}
            if oof:
                pooled = float(y[test, c].mean())
                slopes = update(pred, oof, y[train], onset[train], onset[test], pooled, c)
            actual = y[test]
            prefix = actual[:, :c + 1]
            report["menus"][tag] = dict(direct_max_abs=delta,
                                         prefix_spread=rms(prefix - prefix.mean(axis=0)),
                                         cut_sd=float(actual[:, c].std()),
                                         cut_span=float(np.ptp(actual[:, c])))
            chosen = {}
            for key, p in pred.items():
                row, chosen[key] = score(tag, key, p, actual, c)
                row["same_choice_as_history"] = np.array_equal(chosen[key], chosen["history"])
                rows.append(row)
            np.savez_compressed(OUT / f"{tag}.npz", train=names[train], test=names[test],
                                time=TIME, input_bins=u[test], true=actual, methods=list(pred),
                                forecasts=np.stack(list(pred.values())), choices=np.stack(list(chosen.values())),
                                **{f"beta_{s}": b for s, b in beta.items()},
                                **{f"gain_{s}": b for s, b in slopes.items()})
    with Path("evidence/pulse_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path("evidence/pulse_checked.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Verified shared cuts, branch order, direct equivalence and no-repeat collapse.")


if __name__ == "__main__":
    main()
