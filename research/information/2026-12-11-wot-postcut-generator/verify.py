"""Reconstruct output from saved states and generators with an independent solver."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import check_grad

from generator import generator, integrate_loss, modes, velocity_loss


def propagate(vector, rates, start, stop):
    borders = [start] + ([2.] if start < 2 < stop else []) + [stop]
    state = vector
    for lo, hi in zip(borders[:-1], borders[1:]):
        if hi > lo:
            generator_pair = rates[int(lo >= 2)]
            state = solve_ivp(lambda t, x: generator_pair.T @ x, (lo, hi), state, rtol=1e-11, atol=1e-13).y[:, -1]
    return state


def replay(path, scores):
    error = {"predictions": 0., "composition": 0., "row_mass": 0., "score": 0.}
    checked = 0
    with np.load(path) as cached:
        decoded = cached["decoder"]
        for key in [k for k in cached if k.endswith("_rates")]:
            stem, _, _ = key.rpartition("_rates")
            folder, method = stem.split("_", 1)
            generators = cached[key]
            error["row_mass"] = max(error["row_mass"], float(abs(generators.sum(axis=-1)).max()))
            assert np.min(generators[:, :, ~np.eye(6, dtype=bool)]) >= 0
            for label in ("main", "extra"):
                ages = cached[f"{label}_ages"]
                for condition, initial in (("open", cached["cached_start"]), ("update_D8", cached["observed_cut"])):
                    independent = []
                    for q in generators:
                        values = []
                        for age in ages:
                            whole = propagate(initial, q, 0, age)
                            intermediate = age * .61
                            chained = propagate(propagate(initial, q, 0, intermediate), q, intermediate, age)
                            error["composition"] = max(error["composition"], float(abs(chained - whole).max()))
                            assert whole.min() >= -1e-10 and abs(whole.sum() - 1) < 1e-10
                            values.append(decoded.T @ whole)
                        independent.append(values)
                    prediction = cached[f"{folder}_{label}_{method}_{condition}"]
                    error["predictions"] = max(error["predictions"], float(abs(np.array(independent) - prediction).max()))
                    if label == "main":
                        y = cached["main_actual"]
                        residual = independent[1] - np.array(independent[0]) - (y[1] - y[0])
                        score = np.linalg.norm(residual) / np.sqrt(residual.size)
                        reported = scores["fits"][folder]["scores"]["main"]["main"][f"{method}_{condition}"]["branch"]
                        error["score"] = max(error["score"], float(abs(score - reported)))
                    checked += prediction.size
            for name, reset in (("keep", False), ("reset", True)):
                values = np.stack([[decoded.T @ propagate(p, q, 0 if reset else 2, a - 2 if reset else a)
                                    for a in (4, 8)] for p, q in zip(cached["observed_D10"], generators)])
                prediction = cached[f"{folder}_{method}_{name}_D10"]
                error["predictions"] = max(error["predictions"], float(abs(values - prediction).max()))
                checked += prediction.size
    assert max(error.values()) < 1e-8
    return {"maximum_error": error, "prediction_values": checked}


def gradients():
    start = np.array([.1, .1, .1, .4, .2, .1])
    end = start[::-1].copy()
    edges = [(start, 0., 4., end), (end, 0., 2., start), (start, 2., 8., end)]
    baseline = generator(np.linspace(.03, .12, 30))
    result = {}
    for scheme, loss in (("endpoint", integrate_loss), ("velocity", velocity_loss)):
        for mode in ("stationary", "always", "early", "late", "speed"):
            if scheme == "velocity" and mode == "speed":
                continue
            setting, initial, reference = modes(mode, baseline)
            objective = loss(setting, baseline, reference, edges)
            e = check_grad(lambda x: objective(x)[0], lambda x: objective(x)[1], initial)
            assert e < 1e-6
            result[f"{scheme}_{mode}"] = float(e)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    scores = json.loads((args.folder / "scores.json").read_text())
    read = {p.stem: replay(p, scores[p.stem]) for p in sorted(args.folder.glob("*_to_*.npz"))}
    print(json.dumps({"replay": read, "gradient_check": gradients()}, indent=2))


if __name__ == "__main__":
    main()
