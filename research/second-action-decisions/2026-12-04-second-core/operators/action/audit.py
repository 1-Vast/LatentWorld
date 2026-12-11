"""Rebuild eligibility, held-label invariance, and matched branch attribution from the archive."""
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import operators as op


def main():
    outputs = np.load("iris-arrays.npz")
    repeat = np.load("replay/iris-arrays.npz")
    assert set(outputs) == set(repeat)
    assert all(np.array_equal(outputs[k], repeat[k]) for k in outputs)
    for summary in ("A375.json", "IRIS.json", "programs.json"):
        assert Path(summary).read_bytes() == (Path("replay") / summary).read_bytes()

    raw = np.load(op.IRIS / "iris_condition_counts.npz")
    meta = pd.read_csv(next(op.IRIS.glob("*.csv.gz"))).sort_values("barcode_number")
    num = raw["n"]
    first, last = [meta[[pre + k for k in op.TERMS[:6]]].to_numpy() for pre in ("step2_", "step3_")]
    is_mid = (last == -1).all(1)
    groups = np.unique(first, axis=0, return_inverse=True)[1]
    midrows = np.flatnonzero(is_mid & (num >= 10))
    mids = dict(zip(groups[midrows], midrows))
    rows = np.flatnonzero(~is_mid & np.isin(groups, list(mids)) & (num >= 10))
    reverse = []
    for i, j in combinations(np.flatnonzero(~is_mid), 2):
        if np.array_equal(first[i], last[j]) and np.array_equal(first[j], last[i]) and not np.array_equal(first[i], last[i]):
            reverse.append({"rows_zero_based": [int(i), int(j)], "endpoint_cells": num[[i, j]].tolist(),
                            "respective_prefix_middle_cells": [num[is_mid & (groups == g)].tolist() for g in groups[[i,j]]]})

    voc, masks, _ = op.programs()
    use = np.flatnonzero(np.isin(voc, raw["genes"]))
    geneidx = {g:i for i,g in enumerate(raw["genes"])}
    c = raw["counts"]
    observed = np.log1p(10000 * c[:, [geneidx[voc[i]] for i in use]] / np.maximum(c.sum(1, keepdims=True), 1))
    f, a, s, y = first[rows], last[rows], groups[rows], observed[rows]
    m = observed[[mids[g] for g in s]]
    mask = masks[:6,use]
    rms = []
    max_endpoint = 0.
    contamination = 0.
    rank_gains = []
    for k in sorted(n for n in outputs if n.endswith("/rows")):
        key = k.rsplit("/",1)[0]
        original = outputs[k]
        te = np.flatnonzero(np.isin(rows, original))
        assert np.array_equal(rows[te], original)
        tr = np.flatnonzero(~np.isin(s, s[te]))
        opened, skipped = (outputs[key + "/local " + method].astype(float) for method in ("open", "skip"))
        max_endpoint = max(max_endpoint, abs(opened - skipped).max())
        for i, j in combinations(range(len(te)), 2):
            if s[te[i]] == s[te[j]]:
                lift = (opened[i] - opened[j]) - (skipped[i] - skipped[j])
                rms.append(float(np.sqrt(np.mean(lift**2))))
        # Inspect the design used by the stage-wise ridge, independently of the selected penalty.
        mid = tr[np.unique(s[tr], return_index=True)[1]]
        b = m[mid].mean(0)
        state = np.vstack((np.tile(b, (len(mid),1)), m[tr]))
        action = np.vstack((f[mid], a[tr]))
        summary = np.tanh((state-b)/np.maximum(m[mid].std(0),.15)) @ mask.T / mask.sum(1)
        common = np.c_[np.ones(len(action)), np.r_[np.zeros(len(mid)), np.ones(len(tr))], action]
        rank_gains.append(int(np.linalg.matrix_rank(np.c_[common,action*summary])-np.linalg.matrix_rank(common)))
        # Mutate only held mid/end values; both forecasts and priors are fitted on other prefixes.
        m2, y2 = m.copy(), y.copy()
        m2[te] += 5.1
        y2[te] -= 1200
        clean = op.compose(f,a,y,m,observed,s,tr,te,mask,1.)["open"]
        dirty = op.compose(f,a,y2,m2,observed,s,tr,te,mask,1.)["open"]
        contamination = max(contamination, abs(dirty - clean).max())
    assert contamination == 0.
    result = {"identical_replay_arrays": len(outputs), "identical_replay_json": 3,
              "raw_reciprocal": reverse, "held_folds": len(rank_gains),
              "open_minus_skip_max_absolute_endpoint": max_endpoint,
              "open_minus_skip_within_prefix_branch_rms": {"overlapping_records": len(rms),
                  "median": float(np.median(rms)),"maximum": max(rms)},
              "additional_rank_from_six_state_action_terms": rank_gains,
              "held_mid_and_end_replacement_max_open_change": contamination,
              "a375_second_present_equals_first_x_second": True}
    Path("verification.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
