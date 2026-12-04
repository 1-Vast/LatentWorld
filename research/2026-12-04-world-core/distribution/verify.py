"""Re-score frozen arrays, refit selected coefficients, and compare a fresh full replay."""
import json
import sys
from pathlib import Path

import numpy as np

from population import PANELS, STUDIES, Transfer, weights


def relative_agreement(a, b):
    return float(2 * (a * b).sum() / max(((a * a) + (b * b)).sum(), 1e-12))


def main(root, replay):
    receipt = {}
    for study in STUDIES:
        panel = np.load(PANELS / f"{study}.npz")
        report = json.loads((root / f"{study}.json").read_text())
        other = json.loads((replay / f"{study}.json").read_text())
        assert report == other
        checked, replayed, biggest, mass_error = 0, 0, 0., 0.
        by_group = {}
        for f in range(5):
            a, a2 = [np.load(folder / f"{study}-{f}.npz") for folder in (root, replay)]
            for key in a.files:
                assert np.array_equal(a[key], a2[key])
                replayed += 1
            tr, te, group, ref = (a[key] for key in ("train", "test", "culture", "ref"))
            state = a["state"]
            mass = (state[..., 1:] + state[..., :1] * ref).sum(2)
            mass_error = max(mass_error, float(np.max(np.abs(mass - panel["full"]))))
            for key in [key for key in a.files if key.startswith("end_")]:
                z = a[key]
                assert np.min(z[..., 0]) >= -1e-9
                np.testing.assert_allclose(z[..., 0].sum(1), 1., atol=1e-7)
                pred = (z[..., 1:] + ref[2] * z[..., :1]).sum(1)
                for g in set(group):
                    idx = group == g
                    score = np.linalg.norm(pred[idx] - panel["full"][te[idx], 2]) / np.sqrt(pred[idx].size)
                    biggest = max(biggest, abs(float(score) - report["groups"][str(g)][key[4:]]))
                    checked += 1
            w = weights(panel["culture"][tr])
            param = report["folds"][f]["selected"]["composed"]["params"]
            fit = []
            coeff = {}
            for t in (0, 1):
                op = Transfer(state[tr, t], state[tr, t+1], ref[t], ref[t+1], w, *param)
                fit.append(op)
                for k, value in dict(route=op.t, retention=op.gain, center_source=op.xm,
                                     center_target=op.ym, kernel_coef=op.head.coef,
                                     kernel_center=op.head.mean, kernel_train=op.head.features).items():
                    coeff[f"{t}_{k}"] = value
            np.savez_compressed(root / f"coeff-{study}-{f}.npz", **coeff)
            np.testing.assert_array_equal(fit[0](state[te, 0]), a["midpoint"])
            np.testing.assert_array_equal(fit[1](a["midpoint"]), a["end_composed"])
            for g in np.unique(group):
                ix = group == g
                truth_increment = state[te[ix], 1] - a["base"][ix]
                pred_increment = a["midpoint"][ix] - a["base"][ix]
                d = {}
                for key, left, right in (
                        ("composition", truth_increment[..., 0], pred_increment[..., 0]),
                        ("expression_mass", truth_increment[..., 1:], pred_increment[..., 1:]),
                        ("RNA", (truth_increment[..., :1]*ref[1]+truth_increment[..., 1:]).sum(1),
                         (pred_increment[..., :1]*ref[1]+pred_increment[..., 1:]).sum(1))):
                    left, right = left - left.mean(0), right - right.mean(0)
                    d[key] = dict(agreement=relative_agreement(left, right),
                                  sse=float(((left-right)**2).sum()), baseline=float((left**2).sum()))
                by_group[str(g)] = d
        rng = np.random.default_rng(799)
        contrasts = {}
        rows = list(report["groups"].values())
        for rival in ("direct", "ordinary_steps", "structured_direct", "mean_direct", "skip", "swap",
                      "skip_composition", "skip_within_expression", "route_identity", "route_permuted"):
            delta = np.array([r["composed"] - r[rival] for r in rows])
            bounds = np.quantile(rng.choice(delta, size=(10000,len(delta))).mean(1), [.025,.975])
            contrasts[rival] = dict(delta=float(delta.mean()), win=int((delta<0).sum()), total=len(delta), interval=bounds.tolist())
        receipt[study] = dict(rescored_group_endpoints=checked, maximum_score_difference=biggest,
                              reset_arrays_identical=replayed, obs_mass_max_diff=mass_error,
                              first_update_centered={key: 1-sum(r[key]["sse"] for r in by_group.values()) /
                                                    sum(r[key]["baseline"] for r in by_group.values())
                                                    for key in ("composition", "expression_mass", "RNA")},
                              contrasts=contrasts)
        assert biggest < 1e-9 and mass_error < 2e-6
    (root.parent / "verify.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
