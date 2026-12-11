"""Check held-arm bookkeeping and reconstruct the population flows independently."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm


def replay(mass, action, duration, age, weights, kind):
    if kind == "mass1":
        return mass * np.exp(weights[action] * duration/10)
    generator = np.diag(weights[2*action:2*action+2])
    if kind == "exchange2":
        generator += weights[7] * np.array([[-1, 1], [1, -1]])
    if kind == "age2":
        generator += weights[7] * (age + duration/2) / 10 * np.eye(2)
    return expm(generator * duration/10) @ mass


def start_state(clock, first_action, weights, kind):
    t, r = clock
    if kind == "mass1":
        mass = np.array([1.0])
    else:
        fraction = 1/(1+np.exp(-weights[6]))
        mass = np.array([fraction, 1-fraction])
    return replay(replay(mass, first_action, t, 0, weights, kind), 2, r, t, weights, kind)


def verify(path, original):
    with (path / "scores.json").open() as stream:
        archive = json.load(stream)
    assert len(archive["folds"]) == 36
    count = 0
    replay_count = 0
    discrepancy = 0.0
    for fold in archive["folds"]:
        clock = fold["clock"]
        filename = "fold_%d_%d_%d.npz" % (*clock, fold["recovery"])
        with np.load(path / filename) as data, np.load(original / filename) as baseline:
            assert np.array_equal(data["routes"], baseline["evaluation_routes"])
            assert np.array_equal(data["target"], baseline["target"])
            assert np.array_equal(data["actual_cut"], baseline["actual_cut"])
            assert all(row[2] == fold["recovery"] for row in data["routes"])
            count += len(data["target"])
            for name, recorded in fold["metrics"].items():
                error = data[name][0] - data["target"]
                contrast_error = error.reshape(-1, 4) @ [1, -1, -1, 1]
                assert np.isclose(recorded["endpoint_mse"], error @ error/len(error), atol=1e-12)
                assert np.isclose(recorded["double_difference_mse"], np.mean(contrast_error**2), atol=1e-12)
            for kind, params in fold["parameters"].items():
                w = params["weights"]
                assert not params["status"] == 0
                for i, (origin, t, r, action) in enumerate(data["routes"]):
                    cut = start_state(clock, origin % 2, w, kind)
                    age = sum(clock)
                    updated = cut / cut.sum() * (1 + data["actual_cut"][i])
                    swapped = start_state(clock, 1-origin%2, w, kind)
                    variants = {kind: cut, f"{kind}_observed": updated}
                    if kind != "mass1":
                        variants[f"{kind}_swap_composition"] = swapped / swapped.sum() * cut.sum()
                    for name, state in variants.items():
                        future = replay(replay(state, action, t, age, w, kind), 2, r, age+t, w, kind)
                        assert np.min(future) >= -1e-13
                        expected = [future.sum()-1, state.sum()-1]
                        discrepancy = max(discrepancy, np.max(np.abs(expected-data[name][:, i])))
                        replay_count += 1
    assert count == 432
    assert discrepancy < 1e-10
    return {"n_folds": 36, "n_endpoints": count, "n_replayed_model_paths": replay_count,
            "max_error_against_independent_expm": float(discrepancy)}


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
