"""Nested calibration and held-donor error attribution for the SUM-seq history contrasts."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import sum_flow as base


METHODS = ("flow_future", "flow_static", "direct_rbf", "direct_ridge")


def fit_single(cells, donor, complete):
    available = {k: v for k, v in cells.items() if k[0] == donor and (k[2] == 0 or k[1] in complete)}
    assert len(available) == 6 + len(complete)
    cuts = base.cutpoints(available, [donor], complete)
    x, delta = base.profile(available, [donor], complete, cuts)
    models = base.fit_methods(x, delta, complete)
    branches = np.stack([[models[m].branch(h) for h in x] for m in METHODS])
    return cuts, branches


def inner_observations(cells, train, outer_complete, phase, fits):
    """One record per independent-donor direction and eligible validation pair."""
    rows, truths, preds = [], [], []
    for fit_d, val_d in (train, train[::-1]):
        for a, b in combinations(outer_complete, 2):
            complete = tuple(h for h in outer_complete if phase == "seen" or h not in (a, b))
            key = fit_d, complete
            if key not in fits:
                fits[key] = fit_single(cells, fit_d, complete)
            cuts, pred = fits[key]
            dy = [base.cdf(cells[val_d,h,1][1], cuts) - base.cdf(cells[val_d,h,0][1], cuts)
                  for h in (a, b)]
            rows.append([fit_d, val_d, a, b] + [int(h in complete) for h in range(6)])
            truths.append(dy[0] - dy[1])
            preds.append(pred[:,a] - pred[:,b])
    return np.asarray(rows), np.stack(truths), np.stack(preds)


def shrinkage(y, p):
    # y: pair x feature, p: pair x method x feature. Equal pair/feature weights.
    denom = np.sum(p*p, axis=(0, 2))
    dot = np.sum(p*y[:, None, :], axis=(0, 2))
    g = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    return np.clip(g, 0., 1.)


def diagnostic(y, p):
    sy, sp, dot = [float(np.mean(v)) for v in (y*y, p*p, y*p)]
    mse = float(np.mean((y-p)**2))
    np.testing.assert_allclose(mse, sy - 2*dot + sp, rtol=1e-11, atol=1e-14)
    oracle = float(np.clip(dot/sp, 0., 1.)) if sp else 0.
    return dict(truth_energy=sy, prediction_energy=sp, alignment=dot,
                cosine=dot/np.sqrt(sy*sp) if sy*sp > 0 else None, mse=mse, rmse=np.sqrt(mse),
                skill_over_zero=1.-mse/sy if sy else None, oracle_gamma=oracle,
                oracle_rmse=float(np.sqrt(np.mean((y-oracle*p)**2))))


def score(truth, common, original, scaled, gamma):
    y = truth[:,0]-truth[:,1]
    def rmse(err):
        return float(np.sqrt(np.mean(err**2)))
    raw = diagnostic(y, original[:,0]-original[:,1])
    tuned = diagnostic(y, scaled[:,0]-scaled[:,1])
    return dict(original=raw, nested=tuned, change_in_double_rmse=tuned["rmse"]-raw["rmse"],
                gamma_mean=float(gamma.mean()), gamma_min=float(gamma.min()), gamma_max=float(gamma.max()),
                gamma_zero_n=int((gamma==0).sum()), gamma_one_n=int((gamma==1).sum()),
                fold_pairs=len(y), common_branch_rmse=rmse(truth-common),
                original_branch_rmse=rmse(truth-original), nested_branch_rmse=rmse(truth-scaled))


def main(panel, run, out):
    donors, histories, cells = base.load_panel(panel)
    with np.load(run/"folds.npz", allow_pickle=False) as data:
        phase, held, pair = data["phase"], data["donor_index"], data["pair_index"]
        train_ids, truth = data["train_donor"], data["truth"]
        methods = data["method"].tolist()
        original = data["pred"][:, [methods.index(m) for m in METHODS]]
        common = data["pred"][:, methods.index("common")]
        assert np.array_equal(data["donors"], donors) and np.array_equal(data["histories"], histories)
    expected = {(ph, d, p) for ph in ("seen", "blocked") for d in range(3)
                for p in combinations(range(6), 2)}
    assert len(held) == len(expected) and {(ph, d, tuple(p)) for ph,d,p in zip(phase,held,pair)} == expected
    np.testing.assert_allclose(common[:,0], common[:,1], atol=0, rtol=0)
    fits, cal = {}, {}
    gammas, calibration_id, traces, inner_y, inner_p = [], [], [], [], []
    for ph, d, p, train in zip(phase, held, pair, train_ids):
        us = tuple(sorted(train))
        assert us == tuple(u for u in range(3) if u != d)
        allowed = tuple(h for h in range(6) if ph == "seen" or h not in p)
        key = d, allowed
        if key not in cal:
            rows, y, pred = inner_observations(cells, us, allowed, ph, fits)
            assert len(rows) == (12 if ph == "blocked" else 30)
            ix = len(cal)
            cal[key] = ix, shrinkage(y, pred)
            traces.append(np.column_stack((np.full(len(rows), ix), rows)))
            inner_y.append(y)
            inner_p.append(pred)
        ix, gamma = cal[key]
        gammas.append(gamma)
        calibration_id.append(ix)
    gammas = np.stack(gammas)
    scaled = common[:,None] + gammas[:,:,None,None]*(original-common[:,None])
    report = {}
    for ph in ("blocked", "seen"):
        report[ph] = {}
        for m, name in enumerate(METHODS):
            def subset(mask):
                return score(truth[mask], common[mask], original[mask,m], scaled[mask,m], gammas[mask,m])
            mask = phase == ph
            report[ph][name] = dict(overall=subset(mask),
                                     by_donor={str(v):subset(mask & (held==d)) for d,v in enumerate(donors)})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"alignment.npz", donor_index=held, pair_index=pair, phase=phase,
                        donors=donors, histories=histories, method=METHODS, gamma=gammas, truth=truth,
                        common=common, original=original, calibrated=scaled, calibration_id=calibration_id,
                        inner_rows=np.vstack(traces), inner_double_truth=np.vstack(inner_y),
                        inner_double_pred=np.vstack(inner_p),
                        inner_columns=["calibration_id","fit_donor","validation_donor","history_a",
                                       "history_b"]+[f"stimulated_{h}_in_fit" for h in range(6)])
    summary = dict(independent_donors=len(donors), distinct_single_donor_fits=len(fits),
                   distinct_calibrations=len(cal), oracle_uses_evaluation_labels=True, scores=report)
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.panel, args.run, args.out)
