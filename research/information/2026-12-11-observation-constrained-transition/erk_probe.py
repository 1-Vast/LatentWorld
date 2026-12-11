"""Fit from well snapshots, then evaluate a sealed track-based compression witness."""

import argparse
import csv
from pathlib import Path

import numpy as np

from allowed import methods, reader_set
from kernel import fit_one, ridge_predict


ENDS = np.arange(109, 190, 10)
CUT = 4
START = 2
ATOMS = np.arange(8)
HEIGHT = ATOMS // 2
BITS = np.column_stack(((HEIGHT >> 1) & 1, HEIGHT & 1, ATOMS & 1))
OUTCOME = np.column_stack((HEIGHT >= 2, HEIGHT == 3))


def raw_panel(path):
    with np.load(path, allow_pickle=False) as archive:
        y = archive["y"]
        steps = np.column_stack([np.sum(np.where(np.isfinite(y[:, t-5:t]), y[:, t-5:t], 0), axis=1)
                                 / np.maximum(1, np.isfinite(y[:, t-5:t]).sum(1))
                                 for t in ENDS])
        counts = np.column_stack([np.isfinite(y[:, t-5:t]).sum(1) for t in ENDS])
        steps[counts != 5] = np.nan
        future = archive["proteins"][:, list(archive["protein_names"]).index("FRA1_nuc")]
        day, well, arm = (archive[k].astype(str) for k in ("plate", "well", "arm"))
        rows = [dict(day=d, well=w, action=int(a == "inhibit"),
                     level=steps[m], slope=steps[m] - np.column_stack([
                         np.mean(y[m, t-10:t-5], axis=1) for t in ENDS]),
                     protein=future[m])
                for d, w, a in np.unique(np.column_stack([day, well, arm]), axis=0)
                for m in [(day == d) & (well == w) & (arm == a)]]
    return rows


def encode(row, level, slope):
    x, d = row["level"], row["slope"]
    z = 2 * np.searchsorted(level, x) + (d > slope)
    z[~(np.isfinite(x) & np.isfinite(d))] = -1
    hist = np.stack([np.bincount(t[t >= 0], minlength=8) for t in z.T])
    assert min(hist.sum(1)) >= 30
    return z, hist / hist.sum(1, keepdims=True)


def fit_models(train, h):
    kernels, allowed, shuffled = [], [], []
    for action in (0, 1):
        selected = [i for i, r in enumerate(train) if r["action"] == action]
        # After the cut only use measured endpoints one and two hours out.
        x = np.vstack([h[i][CUT:CUT+2] for i in selected])
        y = np.vstack([h[i][CUT+1:CUT+3] for i in selected])
        if action == 0:
            x = np.vstack([x, *[val[START:CUT] for val in h]])
            y = np.vstack([y, *[val[START+1:CUT+1] for val in h]])
        kernel, _ = fit_one(x, y, "independent")
        kernels.append(kernel)
        a, b = [], []
        for hour in (1, 2):
            x = h[selected, CUT]
            y = h[selected, CUT + hour] @ OUTCOME
            nominal = np.linalg.matrix_power(kernel, hour) @ OUTCOME
            reader, _ = reader_set(x, y, nominal, np.zeros(y.shape[1]))
            baseline = x @ nominal
            other, _ = reader_set(x, baseline + np.roll(y - baseline, 1, axis=0),
                                  nominal, np.zeros(y.shape[1]))
            a.extend(reader)
            b.extend(other)
        allowed.append(a)
        shuffled.append(b)
    return kernels, allowed, shuffled


def train_direct(train, hist, start):
    # Models only use early training horizons. Time enters a fixed affine feature.
    pairs, target = [], []
    for t in (1, 2):
        for row, h in zip(train, hist):
            pairs.append((h[start], row["action"], t))
            target.append(h[CUT+t])
    x = np.stack([np.r_[p, a, t, a*p, t*p] for p, a, t in pairs])
    y = np.stack(target)
    return x, y


def observable_witness(z, p, compressed, arm, allowed):
    rows = []
    delta = compressed - p
    for t in (1, 2):
        mask = (z[:, CUT] >= 0) & (z[:, CUT+t] >= 0)
        count = np.bincount(z[mask, CUT], minlength=8)
        missing = np.sum(np.abs(delta[count == 0]))
        if missing > 1e-10:
            continue
        for j in range(OUTCOME.shape[1]):
            target = OUTCOME[z[mask, CUT+t], j]
            conditional = np.bincount(z[mask, CUT], weights=target, minlength=8) / np.maximum(count, 1)
            reader = allowed[arm][(t-1)*OUTCOME.shape[1]+j]
            actual = delta @ conditional
            lo, hi = delta @ reader.extreme(-delta), delta @ reader.extreme(delta)
            rows.append((float(actual), float(lo), float(hi), float(np.abs(delta).sum())))
    return rows


def score(out, panel_path):
    source, transfer = (raw_panel(panel_path / f"dose{x}.npz") for x in (10, 1))
    records, witness = [], []
    for day in sorted({r["day"] for r in source}):
        train = [row for row in source if row["day"] != day]
        seen = np.concatenate([row["level"][:,CUT][np.isfinite(row["slope"][:,CUT])] for row in train])
        variation = np.concatenate([row["slope"][:,CUT] for row in train])
        level = np.quantile(seen, [.25, .5, .75])
        slope = np.nanmedian(variation)
        _, train_h = zip(*(encode(row, level, slope) for row in train))
        train_h = np.stack(train_h)
        kernels, allowed, shuffled = fit_models(train, train_h)
        forward = [np.column_stack([kern @ OUTCOME, kern @ kern @ OUTCOME]) for kern in kernels]
        direct = {name: train_direct(train, train_h, start)
                  for name, start in (("open", START), ("measured", CUT))}
        # A separate frozen readout of Fra-1 uses source well means and end-state histograms.
        proteins = np.asarray([np.nanmean(row["protein"]) for row in train])
        mean, sigma = proteins.mean(), proteins.std()
        protein_reader = np.linalg.solve(train_h[:,-1].T @ train_h[:,-1]+.08*np.eye(8),
                                         train_h[:,-1].T @ ((proteins-mean)/sigma))
        for dose, data in ((10, source), (1, transfer)):
            test = [row for row in data if row["day"] == day]
            coded, hist = zip(*(encode(row, level, slope) for row in test))
            arm_idx = [[i for i, w in enumerate(test) if w["action"] == a] for a in (0, 1)]
            arms = np.stack([np.mean([hist[i] for i in ids], axis=0) for ids in arm_idx])
            real = arms[:, CUT+1:]
            protein_delta = np.diff([np.mean([np.nanmean(test[i]["protein"]) for i in ids])
                                     for ids in arm_idx])[0] / sigma
            base = [arms[:, START].mean(0) @ kernels[0] @ kernels[0], arms[:, CUT].mean(0)]
            for budget in (3, 5):
                for mode, p in zip(("open", "measured"), base):
                    states, losses = methods(p, budget, BITS, forward, allowed, shuffled)
                    forecasts = {key: np.stack([[v @ np.linalg.matrix_power(k, t)
                                                for t in (1, 2, 3, 4)] for k in kernels])
                                 for key, (v, _) in states.items()}
                    visible = arms[:, START if mode == "open" else CUT].mean(0)
                    direct_q = np.stack([np.r_[visible, a, t, a*visible, t*visible]
                                         for a in (0, 1) for t in (1, 2, 3, 4)])
                    xdirect, ydirect = direct[mode]
                    forecasts["same_information_direct"] = ridge_predict(xdirect, ydirect, direct_q).reshape(2, 4, 8)
                    forecasts["zero_branch"] = np.broadcast_to(forecasts["dense"][:1], real.shape)
                    delta = (real[1]-real[0]) @ OUTCOME
                    common = {"actual": real, "kernels": kernels, "p": p,
                              "fra1_label": protein_delta, "fra1_readout": protein_reader}
                    for name, pred in forecasts.items():
                        error = (pred[1]-pred[0]) @ OUTCOME - delta
                        fra = (pred[1,-1]-pred[0,-1]) @ protein_reader
                        records.append(dict(day=day, dose=dose, mode=mode, budget=budget, model=name,
                                            seen_mse=np.mean(error[:2]**2), new_horizon_mse=np.mean(error[2:]**2),
                                            fra1_mse=(fra-protein_delta)**2, bound=losses.get(name, "")))
                        common[name + "_prediction"] = pred
                        if name in states:
                            common[name + "_cut"] = states[name][0]
                    np.savez_compressed(out / f"erk_{day}_{dose}_{mode}_K{budget}.npz", **common)
                # Reweight held tracks only for the factual action of each physical well.
                for row, z, h in zip(test, coded, hist):
                    p = h[CUT]
                    states, _ = methods(p, budget, BITS, forward, allowed, shuffled)
                    for name, (v, _) in states.items():
                        if name == "dense":
                            continue
                        probes = observable_witness(z, p, v, row["action"], allowed)
                        witness.extend(dict(day=day, dose=dose, well=row["well"], action=row["action"],
                                            budget=budget, model=name, actual=a, lo=b, hi=c, l1=d)
                                       for a,b,c,d in probes)
    for name, rows in (("ERK_RESULTS", records), ("ERK_WITNESS", witness)):
        with (out / (name + ".csv")).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    score(args.output, args.source)
