"""Score empirical gene-wise laws across independent bulk A549 cultures."""
import argparse
import csv
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np


MARKERS = {"ZBTB16": "7704", "FKBP5": "2289"}
CELLS = ["vehicle_vehicle", "vehicle_dex", "dex_vehicle", "dex_dex"]


def fit(train, markers):
    # The caller supplies only eight libraries, indexed by arm then culture.
    means = train.mean(1)
    eligible = np.isfinite(train).all((0, 1)) & (means.max(0) > np.log(2.))
    axis = np.union1d(np.flatnonzero(eligible), markers)
    full = train[..., axis]
    if not np.isfinite(full).all():
        raise ValueError("A prespecified marker is missing from the training counts")
    m = full.mean(1)
    table = m.reshape(2, 2, -1)
    additive = (table.mean(0, keepdims=True) + table.mean(1, keepdims=True)
                - table.mean((0, 1))).reshape(m.shape)
    residual = full - m[:, None]
    laws = dict(full=full, additive=additive[:, None]+residual,
                swapped_spread=m[:, None]+residual[[2, 3, 0, 1]],
                merged=np.stack([full[[s, s+2]].reshape(4, -1) for s in (0, 1)]))
    np.testing.assert_allclose(laws["swapped_spread"].mean(1), m, atol=1e-12)
    np.testing.assert_allclose(laws["additive"].mean(1), additive, atol=1e-12)
    return axis, eligible[axis], laws


def pair_score(two, target):
    distance = np.abs(two-target).mean(0)
    separation = np.abs(two[1]-two[0])
    return distance-separation/4., distance-separation/2.


def score(laws, arm, truth):
    full = laws["full"][arm]
    pool = laws["merged"][arm % 2]
    empirical, fair = pair_score(full, truth)
    candidates = dict(full_emp2=empirical, full_fair=fair)
    # Each of the six distinct pairs is a two-member empirical forecast.
    # Averaging their scores gives equal ensemble size across the comparison.
    drawn = [pair_score(pool[[i, j]], truth)[0] for i, j in combinations(range(4), 2)]
    candidates["merged_emp2"] = np.mean(drawn, axis=0)
    distance = np.abs(pool-truth).mean(0)
    within0, within1 = np.abs(pool[0]-pool[1]), np.abs(pool[2]-pool[3])
    cross = np.abs(pool[:2, None, :] - pool[None, 2:, :]).mean((0, 1))
    candidates["merged_fair"] = distance - (within0+within1)/8. - cross/4.
    # Independent formula checks the weights of the six distinct pairs.
    np.testing.assert_allclose(candidates["merged_emp2"], distance-(within0+within1+4*cross)/24., atol=1e-12)
    for method in ("additive", "swapped_spread"):
        candidates[method+"_emp2"] = pair_score(laws[method][arm], truth)[0]
    for method, points in (("full", full), ("merged", pool), ("additive", laws["additive"][arm])):
        candidates[method+"_point"] = np.abs(points.mean(0)-truth)
    # Positive paired differences favor the full arm's predictive law.
    for other in ("merged_emp2", "additive_emp2", "swapped_spread_emp2"):
        candidates[other+"_minus_full"] = candidates[other]-empirical
    candidates["merged_fair_minus_full"] = candidates["merged_fair"]-fair
    return candidates


def aggregate(records, subsets):
    result = {}
    for subset in subsets:
        sample_rows = [r for r in records if r["subset"] == subset]
        assays = sorted({r["sample"] for r in sample_rows})
        fields = [k for k in sample_rows[0] if k not in
                  ("split", "arm", "sample", "subset", "genes", "selected_by_any_arm")]
        by_culture, by_arm = {}, {}
        for name in assays:
            rr = [r for r in sample_rows if r["sample"] == name]
            assert len(rr) == 27 and len({r["arm"] for r in rr}) == 1
            by_culture[name] = dict(arm=rr[0]["arm"], splits=len(rr),
                                    scores={k: float(np.mean([r[k] for r in rr])) for k in fields})
        for a in CELLS:
            cultures = [v["scores"] for v in by_culture.values() if v["arm"] == a]
            assert len(cultures) == 3
            by_arm[a] = {k: float(np.mean([v[k] for v in cultures])) for k in fields}
        result[subset] = dict(by_culture=by_culture, by_arm=by_arm,
            four_arm_mean={k: float(np.mean([v[k] for v in by_arm.values()])) for k in fields},
            folds_selected_by_any_arm=len({r["split"] for r in sample_rows if r["selected_by_any_arm"]}))
    return result


def main(panel, out):
    with np.load(panel, allow_pickle=False) as f:
        y = np.asarray(f["expression"], float)
        group = 2*f["history"].astype(int)+f["suffix"].astype(int)
        sample, source = f["sample"], f["biosample"]
        assert len(np.unique(source)) == len(np.unique(sample)) == len(group) == 12
        assert set(f["accession"]) == {f"ERR{5000295+i}" for i in range(12)}
        marker = []
        for name, key in MARKERS.items():
            ix, = np.flatnonzero(f["gene_id"].astype(str) == key)
            assert f["gene_symbol"][ix] == name
            marker.append(ix)
        gene = f["gene"].astype(str)
    rr = [np.flatnonzero(group == arm) for arm in range(4)]
    if [len(x) for x in rr] != [3]*4:
        raise ValueError("Expected three distinct biological samples in each A549 arm")
    out.mkdir(parents=True, exist_ok=True)
    lawdir = out / "laws"
    lawdir.mkdir(exist_ok=True)
    np.savez_compressed(lawdir/"registry.npz", gene=gene, sample=sample, biosample=source,
                        arm=group, arm_names=CELLS, marker=marker)
    records = []
    subsets = ["any_arm", *MARKERS]
    for split, held in enumerate(product(*rr)):
        held = np.asarray(held)
        train = np.array([arm[arm != target] for arm, target in zip(rr, held)])
        assert not np.isin(train, held).any() and len(set(train.ravel())) == 8
        axis, primary, laws = fit(y[train], marker)
        if not primary.any():
            raise ValueError("Empty training-selected primary gene set")
        ix = [np.flatnonzero(axis == m).item() for m in marker]
        truth = y[np.ix_(held, axis)]
        if not np.isfinite(truth).all():
            raise ValueError("Expected finite RNA for all annotated count rows")
        if split == 0:
            poison = y.copy()
            poison[held] = np.nan
            alt_axis, alt_flag, alt_laws = fit(poison[train], marker)
            np.testing.assert_array_equal(alt_axis, axis)
            np.testing.assert_array_equal(alt_flag, primary)
            for k in laws:
                np.testing.assert_array_equal(alt_laws[k], laws[k])
        for a in range(4):
            scores = score(laws, a, truth[a])
            for subset, idx in zip(subsets, [np.flatnonzero(primary), *[[j] for j in ix]]):
                records.append(dict(split=split, arm=CELLS[a], sample=str(source[held[a]]), subset=subset,
                    genes=len(idx), selected_by_any_arm=bool(primary[idx].all()),
                    **{k: float(v[idx].mean()) for k, v in scores.items()}))
        np.savez_compressed(lawdir/f"split_{split:02d}.npz", axis=axis, any_arm=primary,
                            train=train, held=held, truth=truth, **laws)
    assert len(records) == 81*4*3
    with (out/"per_split.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    result = dict(panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(), splits=81,
        cultures_per_arm=3, biosamples=12, primary="Marginal log1p CPM RNA, equal genes within the training any-arm axis. Empirical two-point CRPS. Positive comparator minus full favors retaining history.",
        models="Full uses the two same-arm training cultures. Merged averages CRPS over all six distinct pairs of four cultures with the same suffix. Additive uses a two-factor additive mean and the two centered target-arm residuals. Swapped spread keeps the full mean and uses the other history's centered residual pair at the same suffix.",
        fair="Full subtracts one half of the distance between its two training draws from mean absolute target deviation. Merged estimates a 50:50 two-history mixture using U-statistics within histories and all four cross-history pairs. Interpretation assumes independent exchangeable cultures within each arm; both fair scores can be negative for individual observations.",
        scope="Twelve independent bulk libraries as experimental units. Paired losses compare predictions on the same test observation. Each culture appears in 27 overlapping holdout selections. The scores address per-gene marginal laws; spatial, single-cell and cross-gene joint laws are outside the observations.",
        held_truth_nan_invariance=True, scores=aggregate(records, subsets))
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(**vars(parser.parse_args()))
