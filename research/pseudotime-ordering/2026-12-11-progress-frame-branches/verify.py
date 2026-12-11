"""Replay rotations, cut updates and observed functional scores from saved states."""

import json
from pathlib import Path
import sys

import numpy as np


NAMES = ("fixed", "ordered", "line", "split_line", "full_ridge")


def read(x, archive):
    return np.stack([x[:, a] @ h + b for a, (h, b) in enumerate(
        zip(archive["head"], archive["response_mean"]))], axis=1)


def project_probability(row):
    """Find the simplex threshold independently by solving the mass equation."""
    lo, hi = row.min() - 1, row.max()
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.maximum(row - mid, 0).sum() > 1:
            lo = mid
        else:
            hi = mid
    return np.maximum(row - (lo + hi) / 2, 0)


def verify(folder):
    stats = json.loads((folder / "scores.json").read_text())
    maximum = {"state": 0.0, "composition": 0.0, "objective": 0.0}
    checks = {"state_rows": 0, "half_interval_checks": 0, "observed_swaps": 0}
    local = {x: [] for x in NAMES}
    treatment = {"line_one": [], "fixed_one": [], "direct_raw_cut": []}

    def compare(x, y, item):
        assert np.array_equal(np.isfinite(x), np.isfinite(y))
        both = np.isfinite(x) & np.isfinite(y)
        err = np.max(np.abs(x[both] - y[both]), initial=0.0)
        maximum[item] = max(maximum[item], float(err))
        assert err < 1e-10, (item, err)

    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            start = f["start"]
            zcut = f["observed_cut"]
            truth = f["observed_truth"]
            if path.name.startswith("larry"):
                np.testing.assert_array_equal(start[:, 0], start[:, 1])
            for k in NAMES:
                T = f[k + "_transfer"]
                cut, end, jump = [], [], []
                for a in range(len(T)):
                    cut.append(start[:, a] @ T[a, 0])
                    end.append(start[:, a] @ (T[a, 0] @ T[a, 1]))
                    jump.append(zcut[:, a] @ T[a, 1])
                    if k == "full_ridge":
                        continue
                    R = f[k + "_rotation"]
                    rho, eta = f[k + "_factor"][a]
                    for t in (0, 1):
                        u = f[k + "_chart"][a, t]
                        left, _, right = np.linalg.svd(np.eye(len(u)) + R[a, t])
                        mid_rotation = left @ right
                        compare(mid_rotation @ mid_rotation, R[a, t], "composition")
                        U = np.outer(u, u)
                        D = np.sqrt(eta) * np.eye(len(u)) + (np.sqrt(rho) - np.sqrt(eta)) * U
                        first = D @ mid_rotation.T
                        second = mid_rotation @ D @ R[a, t].T
                        compare(first @ second, T[a, t], "composition")
                        checks["half_interval_checks"] += 1
                cut, end, jump = [np.stack(v, axis=1) for v in (cut, end, jump)]
                compare(cut, f[k + "_cut"], "state")
                compare(end, f[k + "_final"], "state")
                compare(read(end, f), f["prediction_" + k], "state")
                compare(read(jump, f), f["prediction_" + k + "_one"], "state")
                checks["state_rows"] += len(end) * len(T)
                if path.name.startswith("larry"):
                    pp = read(end, f)[..., -5:]
                    fate = np.stack([project_probability(v) for v in pp.reshape(-1, 5)]).reshape(pp.shape)
                    error = fate - truth[..., -5:]
                    local[k].append(error[:, 1] - error[:, 0])
            peers = f["observation_peer_index"]
            eye = np.arange(len(peers))
            if path.name.startswith("larry"):
                assert (np.isfinite(zcut[peers[peers != eye]])).all()
                checks["observed_swaps"] += int((peers != eye).sum())
                for name in ("line_update_full", "line_update_swap"):
                    h = f["line_cut"]
                    source = zcut if name.endswith("full") else h + (zcut - h)[peers]
                    value = np.stack([source[:, a] @ t[1] for a, t in enumerate(f["line_transfer"])], axis=1)
                    compare(read(value, f), f["prediction_" + name], "state")
            else:
                pfi, fx = f["pair_ids"]
                actual = truth[:, 0, fx] - truth[:, 0, pfi]
                np.testing.assert_allclose(actual, f["technical_margin"].mean(1), atol=1e-12)
                for name in treatment:
                    values = f["prediction_" + name][:, 0]
                    choice = np.sign(values[:, fx] - values[:, pfi])
                    treatment[name].append(np.where(choice * actual > 0, 0,
                                                     np.where(choice == 0, 0.5, 1)) * np.abs(actual))
    assert checks["observed_swaps"] == stats["larry"]["swap_clones"]
    for name, blocks in local.items():
        compute = np.sqrt(np.mean(np.concatenate(blocks)**2))
        compare(np.array(compute), np.array(stats["larry"]["open"][name]["fate_branch"]), "objective")
    for name, rows in treatment.items():
        compare(np.array(np.mean(rows)), np.array(stats["chla"]["from_ec2"][name]["regret"]), "objective")
    return dict(checks=checks, max_difference=maximum)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
