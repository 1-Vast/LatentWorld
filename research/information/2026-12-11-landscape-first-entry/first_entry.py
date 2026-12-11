"""Tracked ERK first sampled entry, with held-day comparison of state projections."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import logsumexp, softmax

from progress import history, project, read_panel, reference, take, well_weights


START, CUT, PLACEBO, STEP = 128, 148, 108, 5
N_STEPS = 8
SCORE = np.array([1, 3, 7])
MODES = ("open", "updated")
STATES = ("level", "momentum", "root", "neutral")
INPUTS = ("y", "day", "well", "arm", "source_row")


def quantile(x, w, p):
    order = np.argsort(x, kind="stable")
    return np.interp(p, np.cumsum(w[order]) / w.sum(), x[order])


def take_inputs(d, mask):
    return take({key: d[key] for key in INPUTS}, mask)


def features(d, frame, ref, tree):
    x = history(d, frame)
    valid = np.isfinite(x).all(axis=1)
    ranks = np.full((len(x), 2), np.nan)
    ranks[valid] = project(x[valid], ref, tree)[0]
    return np.column_stack([x, x[:, 2] - x[:, 1], ranks])


def panel(d, cut, ref, tree):
    grid = cut + STEP * np.arange(1, N_STEPS + 1)
    observations = np.column_stack([history(d, t)[:, -1] for t in grid])
    early = features(d, cut - (CUT - START), ref, tree)
    current = features(d, cut, ref, tree)
    eligible = np.isfinite(early).all(axis=1)
    complete = eligible & np.isfinite(current).all(axis=1) & np.isfinite(observations).all(axis=1)
    return early, current, observations, eligible, complete


def outcomes(x, threshold):
    hit = x > threshold
    return np.maximum.accumulate(hit, axis=1), hit


def group_mean(x, d, arm=None):
    if arm is not None:
        selected = d["arm"] == arm
        return group_mean(x[selected], take(d, selected))
    return well_weights(d) @ x


def readout_design(x, scale=None):
    raw = x[:, [0, 1, 2, 4, 5]]
    if scale is None:
        scale = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-8)
    z = (raw - scale[0]) / scale[1]
    i, j = np.triu_indices(z.shape[1])
    return np.column_stack([np.ones(len(z)), z, z[:, i] * z[:, j]]), scale


def direct(x, test, hit, weights):
    design, scale = readout_design(x)
    design_test = readout_design(test, scale)[0]
    n_features = design.shape[1]
    times = np.argmax(np.column_stack([hit, np.ones(len(hit), dtype=bool)]), axis=1)
    target = np.eye(N_STEPS + 1)[times]
    penalty = np.full((n_features, 1), 0.02)
    penalty[0] = 1e-6

    def objective(flat):
        coefs = flat.reshape(n_features, N_STEPS + 1)
        logits = design @ coefs
        error = logsumexp(logits, axis=1) - (target * logits).sum(axis=1)
        loss = weights @ error + 0.5 * np.sum(penalty * coefs ** 2)
        grad = design.T @ (weights[:, None] * (softmax(logits, axis=1) - target))
        return loss, (grad + penalty * coefs).ravel()

    fit = minimize(objective, np.zeros(n_features * (N_STEPS + 1)), jac=True,
                   method="L-BFGS-B", options={"ftol": 1e-10, "gtol": 1e-7})
    assert fit.success, fit.message
    coefs = fit.x.reshape(n_features, N_STEPS + 1)
    prediction = np.cumsum(softmax(design_test @ coefs, axis=1), axis=1)[:, :-1]
    return prediction, coefs, scale


def state(x, edges, auxiliary, column):
    bins = np.searchsorted(edges, x[:, 2], side="left")
    if column is None:
        return bins
    return 2 * bins + (x[:, column] > auxiliary)


def fit_kernels(f, train, encode, n):
    # Controls share one observed 30-minute kernel across the prefix and suffix.
    counts = np.full((2, n, n), 0.2)
    for left in range(START, CUT + N_STEPS * STEP, STEP):
        right = left + STEP
        for arm in ((0,) if left < CUT else (0, 1)):
            mask = np.isfinite(f[left]).all(axis=1) & np.isfinite(f[right]).all(axis=1)
            if left >= CUT:
                mask &= train["arm"] == arm
            weight = well_weights(take_inputs(train, mask)) * mask.sum()
            np.add.at(counts[arm], (encode(f[left][mask]), encode(f[right][mask])), weight)
    return counts / counts.sum(axis=2, keepdims=True)


def marked(initial, matrix, region):
    survivors = initial.copy()
    cdf = []
    for _ in range(N_STEPS):
        survivors = survivors @ matrix
        survivors[:, region] = 0
        cdf.append(1 - survivors.sum(axis=1))
    return np.column_stack(cdf)


def swap_aux(mass, d):
    by_level = mass.reshape((len(mass), -1, 2))
    marginal = by_level.sum(axis=2, keepdims=True)
    conditional = np.divide(by_level, marginal, out=np.full_like(by_level, 0.5), where=marginal > 0)
    groups = np.column_stack([d["well"], marginal[:, :, 0].argmax(axis=1)])
    shuffled = conditional.copy()
    for group in np.unique(groups, axis=0):
        ids = np.flatnonzero(np.all(groups == group, axis=1))
        ids = ids[np.argsort(d["source_row"][ids])]
        shuffled[ids] = conditional[np.roll(ids, 1)]
    return (marginal * shuffled).reshape(mass.shape)


def rates(f, occupancy, d, threshold, complete):
    hit, at = outcomes(f[complete], threshold)
    cohort = take_inputs(d, complete)
    below = occupancy[complete, 2] <= threshold
    score = {}
    for arm in (0, 1):
        subset = cohort["arm"] == arm
        score[str(arm)] = {
            "complete": int(subset.sum()), "wells": int(len(np.unique(cohort["well"][subset]))),
            "first_entry": group_mean(hit, cohort, arm)[SCORE].tolist(),
            "occupancy": group_mean(at, cohort, arm)[SCORE].tolist(),
            "entry_then_exit": group_mean(hit & ~at, cohort, arm)[SCORE].tolist(),
            "below_at_cut": int((below & subset).sum()),
            "entry_then_exit_below_at_cut": group_mean(
                (hit & ~at)[below], take(cohort, below), arm)[SCORE].tolist(),
        }
        # With fixed-cohort snapshot occupancies, max of margins and clipped sum
        # are sharp bounds for a union without identity links.
        marginal = group_mean(at, cohort, arm)
        score[str(arm)]["snapshot_union_bounds"] = [
            np.maximum.accumulate(marginal)[SCORE].tolist(),
            np.minimum(1, np.cumsum(marginal))[SCORE].tolist()]
    return score


def forecast_scores(pred, hit, d):
    row = np.arange(len(hit))
    factual = pred[row, d["arm"], :]
    actual_diff = group_mean(hit, d, 1) - group_mean(hit, d, 0)
    predicted_diff = group_mean(pred[:, 1] - pred[:, 0], d)
    return {
        "brier": group_mean((factual - hit) ** 2, d)[SCORE].tolist(),
        "real_difference": actual_diff[SCORE].tolist(),
        "predicted_difference": predicted_diff[SCORE].tolist(),
    }


def fold(train, test, dose, day, p, out):
    ref = reference(train, CUT)
    tree = cKDTree(ref["train_projection"])
    f = {frame: features(train, frame, ref, tree) for frame in range(START, 189, STEP)}
    early, current, obs, eligible, complete = panel(test, CUT, ref, tree)
    train_early, train_current, train_obs, _, train_complete = panel(train, CUT, ref, tree)
    train_cut_valid = np.isfinite(train_current).all(axis=1)
    tc = train_current[train_cut_valid]
    weights = well_weights(take_inputs(train, train_cut_valid))
    levels = np.sort([.15, .30, .45, .55, p, .95])
    edges = quantile(tc[:, 2], weights, levels)
    threshold = float(edges[np.flatnonzero(levels == p)[0]])
    observed = obs[complete]
    d = take_inputs(test, complete)
    d_train = take_inputs(train, train_complete)
    hits, occupancy = outcomes(observed, threshold)
    train_hit = outcomes(train_obs[train_complete], threshold)[0]
    summary = {"eligible": int(eligible.sum()), "complete": int(complete.sum()),
               "threshold": threshold, "observed": rates(obs, current, test, threshold, complete), "scores": {}}
    sample = take_inputs(test, eligible)
    possible = np.maximum.accumulate((obs[eligible] > threshold) | ~np.isfinite(obs[eligible]), axis=1)
    certain = outcomes(obs[eligible], threshold)[0]
    summary["censoring_bounds"] = {str(a): [group_mean(h, sample, a)[SCORE].tolist()
                                                         for h in (certain, possible)] for a in (0, 1)}
    pseudo_current = history(train, PLACEBO)
    pvalid = np.isfinite(pseudo_current).all(axis=1)
    cutoff = float(quantile(pseudo_current[pvalid, 2], well_weights(take_inputs(train, pvalid)), p))
    placebo = np.column_stack([history(test, PLACEBO + t * STEP)[:, -1]
                               for t in range(1, N_STEPS + 1)])
    placebo_complete = (np.isfinite(history(test, PLACEBO - (CUT - START))).all(axis=1) &
                        np.isfinite(history(test, PLACEBO)).all(axis=1) & np.isfinite(placebo).all(axis=1))
    placebo_y = outcomes(placebo[placebo_complete], cutoff)[0]
    pd = take_inputs(test, placebo_complete)
    summary["placebo_difference"] = (group_mean(placebo_y, pd, 1) -
                                      group_mean(placebo_y, pd, 0))[SCORE].tolist()
    output = {"row": d["source_row"], "hit": hits, "occupancy": occupancy,
              "arm": d["arm"], "well": d["well"], "edges": edges,
              "reporter_grid": observed, "threshold": np.asarray(threshold)}

    def record(name, pred):
        assert np.isfinite(pred).all() and np.min(pred) >= -1e-12 and np.max(pred) <= 1 + 1e-12
        assert np.min(np.diff(pred, axis=2)) >= -1e-12
        output[name] = pred
        summary["scores"][name] = forecast_scores(pred, hits, d)

    stage = np.stack([group_mean(train_hit, d_train, a) for a in (0, 1)])
    record("stage", np.broadcast_to(stage, (len(d["y"]), 2, N_STEPS)))
    for mode, inp, inp_train in zip(MODES, (early, current), (train_early, train_current)):
        pred = []
        for arm in (0, 1):
            mask = train_complete & (train["arm"] == arm)
            target = outcomes(train_obs[mask], threshold)[0]
            prediction, coefs, scale = direct(inp_train[mask], inp[complete], target,
                                              well_weights(take_inputs(train, mask)))
            pred.append(prediction)
            output[f"{mode}_{arm}_direct_coefs"] = coefs
            output[f"{mode}_{arm}_direct_scale"] = np.asarray(scale)
        record(f"{mode}_direct", np.stack(pred, axis=1))

    for name, column in zip(STATES, (None, 3, 4, 5)):
        auxiliary = None if column is None else quantile(tc[:, column], weights, .5)
        n = 7 if column is None else 14
        region = np.arange(n) // (1 if column is None else 2) > np.flatnonzero(levels == p)[0]

        def encode(x):
            return state(x, edges, auxiliary, column)

        matrices = fit_kernels(f, train, encode, n)
        output[f"{name}_kernels"] = matrices
        output[f"{name}_region"] = region
        if auxiliary is not None:
            output[f"{name}_auxiliary"] = np.asarray(auxiliary)
        first = np.eye(n)[encode(early[complete])]
        start = first @ np.linalg.matrix_power(matrices[0], (CUT - START) // STEP)
        for mode, mass in zip(MODES, (start, np.eye(n)[encode(current[complete])])):
            output[f"{mode}_{name}_mass"] = mass
            record(f"{mode}_{name}", np.stack([marked(mass, mat, region) for mat in matrices], axis=1))
            if column is not None:
                swapped = swap_aux(mass, d)
                output[f"{mode}_{name}_swap_mass"] = swapped
                record(f"{mode}_{name}_swap", np.stack([marked(swapped, mat, region) for mat in matrices], axis=1))
        output[f"{name}_early"] = first
    output.update({f"reference_{k}": value for k, value in ref.items()})
    np.savez_compressed(out / f"dose{dose}_day{day}.npz", **output)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threshold", type=float, default=.75, choices=(.60, .75, .90))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    files = {dose: args.panel / f"dose{dose}.npz" for dose in (10, 1)}
    panels = {dose: read_panel(file)[0] for dose, file in files.items()}
    result = {"inputs": {str(dose): hashlib.sha256(file.read_bytes()).hexdigest()
                          for dose, file in files.items()}, "threshold_quantile": args.threshold, "folds": {}}
    for day in sorted(set(panels[10]["day"])):
        data = panels[10]
        train = take_inputs(data, data["day"] != day)
        for dose, panel_data in panels.items():
            test = take_inputs(panel_data, panel_data["day"] == day)
            result["folds"][f"{dose}_{day}"] = fold(train, test, dose, day, args.threshold, args.out)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
