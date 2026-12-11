"""Recompute identifiability, held-source separation and grouped scores from original measurements."""
import json
import sys
from pathlib import Path

import numpy as np


def geometry(gradients, cov_root, marker, weights, axis):
    a = weights[:, None] * (gradients[0][marker] @ cov_root)
    future = gradients[1] @ cov_root
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    tol = 1.e-3 * max(s[0], 1.e-12)
    observed = int(sum(s > tol))
    c = (np.eye(len(axis)) - np.outer(axis, axis)) @ a
    # Use the null-space projector, avoiding any dependence on the returned basis.
    _, sv, vh = np.linalg.svd(c, full_matrices=True)
    tangent_rank = int(sum(sv > tol))
    projector = np.eye(a.shape[1]) - vh[:tangent_rank].T @ vh[:tangent_rank]
    future_ratio = np.linalg.norm(future @ projector, ord=2) / max(np.linalg.norm(future, ord=2), 1.e-12)
    return observed, tangent_rank, a.shape[1] - tangent_rank, np.linalg.norm(u[:, :observed].T @ axis), future_ratio


def review(root, source, joint):
    ref = json.loads((root / "scores.json").read_text())
    joined = json.loads((root / "joint-scores.json").read_text()) if joint else {}
    results = {}
    for study in ("cuomo", "jerber"):
        panel = np.load(source / f"{study}.npz")
        runs, combos, rows = [], [], []
        metrics = list(ref[study]["metrics"])
        geom_error = src_error = param_error = scores_error = 0.
        geometries = []
        for f in range(5):
            res = root / "results"
            fit = np.load(res / f"fit-{study}-{f}.npz")
            pred = np.load(res / f"{study}-{f}.npz")
            idx = pred["rows"]
            train = fit["train"]
            np.testing.assert_array_equal(idx, fit["test"])
            for split in (train, fit["validation"]):
                for unit in ("donor", "culture"):
                    assert not set(panel[unit][idx]) & set(panel[unit][split])
            y = panel["full"].astype(float)
            src_error = max(src_error, float(abs(pred["truth"]-y[idx,2]).max()),
                            float(abs(pred["true_mid"]-y[idx,1]).max()))
            delta = y[train,1] - y[train,0]
            scale = np.maximum(delta.std(axis=0), .025)
            mu = delta.mean(axis=0)
            param_error = max(param_error, float(abs(scale-fit["scale"]).max()),float(abs(mu-fit["mean"]).max()))
            markers = np.argsort(-abs(mu/scale), kind="stable")[:16]
            np.testing.assert_array_equal(markers, fit["markers"][:16])
            q = mu[markers]/scale[markers]
            q /= np.linalg.norm(q)
            per_row = np.array([geometry(j, fit["cov"], markers, 1/scale[markers], q)
                                for j in fit["direction_geometry"]])
            geom_error = max(geom_error, float(np.max(abs(per_row[:, 2:]-pred["geometry16"]))))
            geometries.append(per_row)
            rows.extend(idx.tolist())
            runs.append({k:pred[k] for k in metrics})
            if joint:
                trial = np.load(root / "combined" / f"joint-{study}-{f}.npz")
                np.testing.assert_array_equal(trial["rows"], idx)
                np.testing.assert_allclose(trial["truth"], y[idx,2], rtol=0, atol=1.e-12)
                combos.append({k:trial[k] for k in joined[study]["scores"]})
        assert sorted(rows) == list(range(len(panel["culture"])))
        g = panel["culture"][rows]
        ids = np.unique(g)
        reference_endpoint = panel["full"][rows,2].astype(float)
        values = {}
        comparisons = 0
        for name, fits, refrow in (("native",runs,ref[study]["metrics"]),
                                     ("joint",combos,joined.get(study,{}).get("per_group",{}))):
            if not fits:
                continue
            t = {}
            for m in fits[0]:
                residual = np.concatenate([f[m] for f in fits])-reference_endpoint
                scores = np.array([np.linalg.norm(residual[g==k])/np.sqrt(residual[g==k].size) for k in ids])
                published = refrow[m]["per_culture"] if name=="native" else refrow[m]
                scores_error = max(scores_error, float(np.max(abs(scores-published))))
                t[m] = float(scores.mean())
                comparisons += len(scores)
            values[name]=t
        gr = np.concatenate(geometries)
        assert max(geom_error,src_error,param_error,scores_error) < 1.e-9
        results[study] = dict(rows=len(rows),cultures=len(ids),scored_culture_method=comparisons,
                              max_geometry_error=geom_error,max_raw_label_diff=src_error,
                              max_train_only_anchor_diff=param_error,max_score_diff=scores_error,
                              median_observed_rank_tangent_rank_null_dim_compatible_future_ratio=np.median(gr,axis=0).tolist(),
                              mean_scores=values)
    return results


if __name__ == "__main__":
    root, source, output = map(Path, sys.argv[1:4])
    output.write_text(json.dumps(review(root,source,"--joint" in sys.argv), indent=2))
