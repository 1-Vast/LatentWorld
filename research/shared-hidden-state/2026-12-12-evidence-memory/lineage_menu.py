"""Run the H sister-screen diagnostic on the frozen MT12 lineage panels."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from sources import sha
from uncertain import Edge, initial


PANELS = {"CHLA9": (6, 48), "A673": (4, 11)}


def ridge(x, y):
    gram = x @ x.T
    penalty = max(float(np.trace(gram) / len(x)), 1e-12)
    return x.T @ np.linalg.solve(gram + penalty * np.eye(len(x)), y)


def walk(edges, start, *, first=0, point=False, swap=False):
    state = start
    for j in range(first, len(edges)):
        state = edges[j].step(state, j, point=point)
        if swap and j == 0:
            state = state._replace(v=start.v + (state.v - start.v)[::-1])
        if not all(np.isfinite(t).all() for t in state):
            raise ValueError("Nonfinite H state")
        if (state.p < 0).any() or (state.p * state.r - state.c**2 < -1e-10).any():
            raise ValueError("Invalid H covariance")
        yield j, state


def cache_edge(saved, label, edge):
    for key in ("x", "a", "b", "noise", "length2", "weight", "dist"):
        saved[f"{label}_{key}"] = getattr(edge, key)


def fit_predict(x, menu, start, cut=None):
    """Fit on legal training paths. Test RNA enters only the named restart."""
    mean = x.mean(0)
    center = x - mean
    rows = center.reshape(-1, x.shape[-1])
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    basis = vt[s > s[0] * 1e-10].T
    if not basis.shape[1]:
        raise ValueError("The training paths have zero centered rank")
    base = menu.mean(0)
    observed = center[:, 1:] @ basis
    read = ridge(observed.reshape(-1, basis.shape[1]), (menu - base).reshape(-1, menu.shape[-1]))
    saved = dict(mean=mean, basis=basis, menu_mean=base, readout=read)
    output = {}

    def record(label, j, v, state=None):
        if state is not None:
            saved[f"state_{label}_{j+1}"] = np.stack(state)
        wide = v if label.endswith("_wide") else v @ basis.T
        z = v @ basis if label.endswith("_wide") else v
        yhat = base[j] + z @ read
        order = np.arange(read.shape[1])[::-1]
        requery = base[j, order] + z @ read[:, order]
        np.testing.assert_allclose(requery[:, order], yhat, atol=1e-12, rtol=1e-12)
        output[label, j] = yhat, mean[j+1] + wide

    for suffix, projection in (("wide", None), ("span", basis)):
        support = center if projection is None else center @ projection
        q = start - mean[0]
        if projection is not None:
            q = q @ projection
        initial_state = initial(q)
        full, plain = [], []
        for j in range(3):
            hist = support[:, :j].mean(1) if j else None
            full.append(Edge(support[:, j], support[:, j+1], hist))
            plain.append(Edge(support[:, j], support[:, j+1]))
            direct = Edge(support[:, 0], support[:, j+1])
            direct_state = direct.step(initial_state, 0)
            record("direct_rna_" + suffix, j, direct_state.v, direct_state)
            cache_edge(saved, f"direct_{suffix}_{j}", direct)
            cache_edge(saved, f"full_{suffix}_{j}", full[-1])
            cache_edge(saved, f"memoryless_{suffix}_{j}", plain[-1])
            flat = ridge(support[:, 0], menu[:, j] - base[j])
            saved[f"direct_menu_{suffix}_{j}"] = flat
            output["direct_menu_" + suffix, j] = base[j] + q @ flat, None
            record("mean_" + suffix, j, np.zeros_like(q))
            record("carry_" + suffix, j, q)
        for label, edges, opts in (
            ("H", full, {}),
            ("point", full, {"point": True}),
            ("memoryless", plain, {}),
            ("swap", full, {"swap": True}),
        ):
            for j, state in walk(edges, initial_state, **opts):
                record(label + "_" + suffix, j, state.v, state)
        if cut is not None:
            measured = cut - mean[1]
            if projection is not None:
                measured = measured @ projection
            restart = initial(measured)._replace(h=q)
            for j, state in walk(full, restart, first=1):
                record("restart_" + suffix, j, state.v, state)
                flat = ridge(np.column_stack((support[:, 0], support[:, 1])), menu[:, j] - base[j])
                saved[f"direct_restart_{suffix}_{j}"] = flat
                output["direct_restart_" + suffix, j] = base[j] + np.column_stack((q, measured)) @ flat, None
    return output, saved


def regrets(pick, wells):
    actual = wells.mean(1)
    win = pick == pick.max()
    weights = win / win.sum()
    delta = np.eye(len(actual)) - weights
    lo, hi = wells.min(1), wells.max(1)
    positive = np.maximum(delta, 0)
    negative = np.minimum(delta, 0)
    low = max(0., float((positive @ lo + negative @ hi).max()))
    high = max(0., float((positive @ hi + negative @ lo).max()))
    return max(0., float((delta @ actual).max())), low, high


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(panel, ids, stages, actions, rna, wells, archive):
    unit_rows, pair_rows = [], []
    menu = wells.mean(-1)
    for fold, pair in enumerate(combinations(range(len(ids)), 2)):
        te = np.array(pair)
        tr = np.setdiff1d(np.arange(len(ids)), te)
        # Training and open-loop inputs are sliced before meeting prediction code.
        blind, _ = fit_predict(rna[tr], menu[tr], rna[te, 0])
        out, saved = fit_predict(rna[tr], menu[tr], rna[te, 0], rna[te, 1])
        for key, values in blind.items():
            for got, expected in zip(out[key], values):
                if expected is not None:
                    np.testing.assert_array_equal(got, expected)
        saved.update(train=ids[tr], held=ids[te], stages=stages, actions=actions, train_rna=rna[tr],
                     train_menu=menu[tr], held_rna=rna[te], held_wells=wells[te])
        for (label, j), (pred, xhat) in out.items():
            saved[f"menu_{label}_{j+1}"] = pred
            if xhat is not None:
                saved[f"rna_{label}_{j+1}"] = xhat
            err = pred - menu[te, j]
            dd_mse = float(2 * err.shape[1] / (err.shape[1] - 1) * np.var(err[0] - err[1]))
            pair_rows.append(dict(panel=panel, fold=fold, first=ids[te[0]],
                                  second=ids[te[1]], model=label, visit=j+1, dd_mse=dd_mse))
            for i, g in enumerate(te):
                regret, low, high = regrets(pred[i], wells[g, j])
                mse = "" if xhat is None else float(np.mean((xhat[i] - rna[g, j+1])**2))
                unit_rows.append(dict(panel=panel, fold=fold, lineage=ids[g],
                                      model=label, visit=j+1, regret=regret,
                                      technical_low=low, technical_high=high,
                                      rna_mse=mse, centered_mse=float(err[i].var())))
        np.savez_compressed(archive / f"{panel}_{fold}.npz", **saved)
    return unit_rows, pair_rows


def summarize(units, pairs):
    by_model = defaultdict(lambda: defaultdict(list))
    for row in units:
        key = row["panel"], row["model"], row["visit"]
        by_model[key][row["lineage"]].append(row)
    dd = defaultdict(lambda: defaultdict(list))
    for row in pairs:
        key = row["panel"], row["model"], row["visit"]
        for lineage in (row["first"], row["second"]):
            dd[key][lineage].append(row["dd_mse"])
    result = []
    for key, lineages in sorted(by_model.items()):
        panel, model, visit = key
        averages = {}
        for metric in ("regret", "technical_low", "technical_high", "rna_mse", "centered_mse"):
            if all(row[metric] != "" for rows in lineages.values() for row in rows):
                averages[metric] = float(np.mean([
                    np.mean([row[metric] for row in rows]) for rows in lineages.values()
                ]))
            else:
                averages[metric] = ""
        result.append(dict(panel=panel, model=model, visit=visit,
                           lineages=len(lineages), folds=sum(map(len, lineages.values())) // 2,
                           dd_rmse=float(np.sqrt(np.mean([np.mean(v) for v in dd[key].values()]))),
                           **averages))
    return result


def run(folder, archive, evidence):
    archive.mkdir(parents=True, exist_ok=False)
    coverage, units, pairs = {}, [], []
    for panel, (n, menu_size) in PANELS.items():
        src = folder / f"{panel}.npz"
        with np.load(src) as data:
            ids = data["lineages"].astype(str)
            stages = data["stages"].astype(str)
            actions = data["actions"].astype(str)
            rna = data["rna"]
            wells = data["replicates"]
        if (ids.shape != (n,) or len(set(ids)) != n or
                stages.shape != (3,) or len(set(stages)) != 3 or
                actions.shape != (menu_size,) or len(set(actions)) != menu_size or
                rna.ndim != 3 or rna.shape[:2] != (n, 4) or
                wells.shape != (n, 3, menu_size, 3) or
                not np.isfinite(rna).all() or not np.isfinite(wells).all() or wells.max() > 0):
            raise ValueError(f"Unexpected archived panel structure in {src}")
        u, p = evaluate(panel, ids, stages, actions, rna, wells, archive)
        units.extend(u)
        pairs.extend(p)
        coverage[panel] = dict(lineages=n, folds=n*(n-1)//2, actions=menu_size, stages=stages.tolist(),
                               rna_axes=rna.shape[-1], source_sha256=sha(src))
    report = summarize(units, pairs)
    # Per-fold identifiers, outcomes and fits stay in the prediction archive.
    write_csv(evidence / "lm_summary.csv", report)
    write_csv(archive / "unit_losses.csv", units)
    write_csv(archive / "pair_losses.csv", pairs)
    with (evidence / "lm_coverage.json").open("x", encoding="utf-8") as fp:
        json.dump(coverage, fp, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("studies/lineage_menu"))
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    opts = parser.parse_args()
    run(opts.inputs, opts.archive, opts.evidence)
