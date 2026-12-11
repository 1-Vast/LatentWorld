"""Jointly test reachable choices, last-layer stability, and proposal support on A673."""
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/lcw_stage2_amplitude50_20261204")
DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from data import ewing
from head import make
from policy import apply, regret


def cross_validated_switches(d, train, lane, mode, policy):
    gains = defaultdict(list)
    for origin in np.unique(d.ids[train]):
        kept = train[d.ids[train] != origin]
        held = train[d.ids[train] == origin]
        rows, _ = make(d, kept, held)
        for row in rows:
            pred = apply(row, lane, mode, policy)[0]["gate"]
            old, new = np.argmax(row["b"]), np.argmax(pred)
            if old != new:
                gains[origin].append(row["y"][new] - row["y"][old])
    return {str(k): float(np.mean(v)) for k, v in gains.items()}


def minimum_shift(design, query, gap, n_actions):
    # Centered utility differences permit equal-and-opposite edits to the two action columns.
    pseudo = np.linalg.pinv(design)
    outside = query - query @ pseudo @ design
    if np.linalg.norm(outside) > 1e-8 * max(1., np.linalg.norm(query)):
        step = -gap * outside / (query @ outside)
    else:
        g = pseudo @ pseudo.T @ query
        if query @ g <= 1e-14:
            return None, None
        step = -gap * g / (query @ g)
    change = design @ step
    cost = float(np.linalg.norm(change) / np.sqrt(2 * len(design) * n_actions))
    assert abs(query @ step + gap) < 1e-8
    return cost, step


def main():
    d, _ = ewing()
    lock = json.loads(Path("lock.json").read_text())["paths"]
    detail = []
    saved = np.load("out/Ewing_pair.npz")
    arrays = {}
    for fold in range(6):
        with open(f"out/Ewing_pair{fold}.pkl", "rb") as handle:
            w = pickle.load(handle)
        tr, te = w["tr"], w["te"]
        rows, _ = make(d, tr, te)
        x = d.start[:, w["cols"]] / w["scale_x"]
        m = d.middle[:, w["cols"]] / w["scale_x"]
        train_center = np.stack([m[tr[d.context[tr] == d.context[i]]].mean(0) for i in tr])
        design = (m[tr] - train_center) @ w["proj"]
        repeats = d.all_doses[tr, 3]
        centered = repeats - np.nanmean(repeats, axis=1, keepdims=True)
        counts = np.isfinite(centered).sum(axis=2)
        noise = float(np.sqrt(np.nanmean(np.nanvar(centered, axis=2, ddof=1) / counts)))
        for lane in ("forecast", "measured"):
            for mode in ("mse", "spo"):
                policy = lock[lane][mode]
                support = cross_validated_switches(d, tr, lane, mode, policy)
                for j, row in enumerate(rows):
                    i = row["row"]
                    first = w["first_delta"][j] + (x[i] - w["first_origin"][j]) @ w["forecast_coef"]
                    state = x[i] + first if lane == "forecast" else m[i]
                    h = (state - w["query_center"][j]) @ w["proj"]
                    p, alpha, _ = apply(row, lane, mode, policy)
                    b, hat, y = row["b"], p["gate"], row["y"]
                    np.testing.assert_allclose(b+h@w["heads"][mode]*w["scale"], p["full"], atol=1e-8)
                    np.testing.assert_allclose(hat, saved[f"{fold}/{j}/{lane}/{mode}/gate"], atol=1e-9)
                    old, new = int(b.argmax()), int(hat.argmax())
                    switched = old != new
                    shift = None
                    if switched:
                        gap = hat[new]-hat[old]
                        shift, step = minimum_shift(design, alpha*h, gap, len(b))
                        if step is not None:
                            changes = np.zeros((len(tr), len(b)))
                            changes[:, new], changes[:, old] = design@step/2, -design@step/2
                            np.testing.assert_allclose(np.sqrt(np.mean(changes**2)), shift)
                    stable = switched and (shift is None or shift > noise)
                    calibrated = bool(support) and np.mean(list(support.values())) > 0
                    cost = lambda q: regret(y,q)
                    detail.append(dict(fold=fold,origin=row["id"],stage=row["stage"],lane=lane,mode=mode,
                        proposal=switched, shift_rms=shift, train_repeat_noise=noise, stable=bool(stable),
                        calibration_proposals=support, common=cost(b), readout=cost(hat),
                        stable_only=cost(hat if stable else b),
                        combined=cost(hat if stable and calibrated else b)))
                    arrays[f"{fold}/{j}/{lane}/{mode}"]=np.stack((b,hat,y))
    np.savez_compressed(DEST/"switch-readout-arrays.npz", **arrays)
    summaries = {}
    for lane in ("forecast", "measured"):
        for mode in ("mse", "spo"):
            rows = [r for r in detail if (r["lane"],r["mode"]) == (lane,mode)]
            means = {k: float(np.mean([r[k] for r in rows])) for k in ("common","readout","stable_only","combined")}
            summaries[lane+"/"+mode] = dict(**means, proposals=sum(r["proposal"] for r in rows),
                noise_stable=sum(r["stable"] for r in rows),
                folds_with_calibration_proposals=len({r["fold"] for r in rows if r["calibration_proposals"]}))
    (DEST/"switch-readout.json").write_text(json.dumps({"rows":detail,"summary":summaries},indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
