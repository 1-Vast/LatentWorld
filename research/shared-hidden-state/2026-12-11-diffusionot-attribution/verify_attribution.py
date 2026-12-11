"""Read saved states and check composition, conditional queries, and step-size scaling."""

import json
from pathlib import Path
import sys

import numpy as np

from jerber import DIRECTIONS


def verify(directory):
    with np.load(directory / "states.npz", allow_pickle=False) as saved:
        maps = saved["transforms"]
        c0 = saved["origin_covariance"]
        c1 = saved["cut_covariance"]
        c2 = saved["final_covariance"]
        start_to_cut, cut_to_final, joint = [maps[:, i] for i in range(3)]
        full = cut_to_final @ start_to_cut
        assert np.allclose(full, joint, atol=1e-8, rtol=0.)
        marginal_checks = [np.max(abs(a @ x @ a.transpose(0, 2, 1) - y)) for a, x, y in
                           ((start_to_cut, c0, c1), (cut_to_final, c1, c2))]
        assert max(marginal_checks) < 1e-8
        drift = saved["drift"]
        time = saved["elapsed"].sum(1)
        stochastic_cross = c0 * np.exp(time[:, None, None] * drift[None, None, :])
        deterministic_cross = c0 @ full.transpose(0, 2, 1)
    data = json.loads((directory / "scores.json").read_text(encoding="utf-8"))
    def projected(matrix):
        return np.einsum("di,nij,dj->nd", DIRECTIONS, matrix, DIRECTIONS)
    std_product = np.sqrt(projected(c0) * projected(c2))
    max_query_error = 0.
    for tag, cross in (("sde", stochastic_cross), ("ode", deterministic_cross)):
        rho = np.clip(projected(cross) / std_product, -1., 1.)
        p = .5 + np.arcsin(rho) / np.pi
        expected = np.asarray([row[tag] for row in data["conditional_probability_by_group"]])
        max_query_error = max(max_query_error, float(np.max(abs(p - expected))))
    assert max_query_error < 1e-9

    # Exact deterministic path with nonzero speed and zero quadratic variation.
    velocity = np.array([1., -.5, 2.])
    increments = {}
    for n in (10, 20, 50, 100):
        time = np.linspace(0., 1., n + 1)
        trajectory = time[:, None] * velocity
        estimator = np.mean(np.diff(trajectory, axis=0) ** 2) * n / 2
        assert np.isclose(estimator, np.mean(velocity ** 2) / (2 * n))
        increments[str(n)] = float(estimator)
    return {"saved_cultures": len(c0), "max_transition_replay_error": float(np.max(abs(full - joint))),
            "max_covariance_replay_error": float(max(marginal_checks)), "max_query_error": max_query_error,
            "deterministic_constant_velocity_path_increment_estimate": increments}


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
