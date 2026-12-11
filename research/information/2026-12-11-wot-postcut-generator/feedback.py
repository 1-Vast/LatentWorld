"""A matched state-versus-time gate on the same fitted early and late generators."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from fit import ACTIONS, load_libraries, representation
from run import aggregate, rmse


def simulate(start, matrices, ages, origin, axis, clock):
    def derivative(t, p):
        fraction = t / 4 if clock else (p - origin) @ axis
        early = expit(8 * (.5 - fraction))
        return p @ (early * matrices[0] + (1 - early) * matrices[1])

    result = solve_ivp(derivative, (0, max(ages)), start, t_eval=ages, rtol=1e-9, atol=1e-11)
    assert result.success
    states = result.y.T
    assert np.min(states) > -1e-9 and np.max(np.abs(states.sum(axis=1) - 1)) < 1e-9
    return states


def score_modes(f, origin, axes, name, out):
    decoder = f["decoder"]
    subsets = {}
    details = {}
    for sample in ("main", "extra"):
        ages = f[f"{sample}_ages"]
        truth = f[f"{sample}_actual"]
        groups = {"main": np.ones(len(ages), dtype=bool)} if sample == "main" else {
            "subday": ages < 2, "middle": (ages > 2) & (ages < 8), "outside": ages > 8}
        actual_branch = truth[1] - truth[0]
        for mode, initial in (("open", f["cached_start"]), ("update", f["observed_cut"])):
            for horizon in (8, 4):
                q = f[f"{horizon}_early_rates"]
                control = f[f"{horizon}_{sample}_early_{'open' if mode == 'open' else 'update_D8'}"]
                for model, feedback in (("phase_step", None), ("smooth_age", False), ("smooth_state", True)):
                    if feedback is None:
                        prediction = control
                    else:
                        prediction = np.stack([simulate(initial, r, ages, origin, u, not feedback)
                                               for r, u in zip(q, axes)]) @ decoder
                    details[f"{sample}_{mode}_{horizon}_{model}"] = prediction
                    for group, mask in groups.items():
                        if not np.any(mask):
                            continue
                        errors = prediction[:, mask] - truth[:, mask]
                        dif = (prediction[1] - prediction[0] - actual_branch)[mask]
                        key = f"{sample}_{group}_{mode}_{horizon}"
                        subsets.setdefault(key, {})[model] = {
                            "factual": rmse(errors[np.isfinite(errors)]),
                            "branch": rmse(dif[np.isfinite(dif)]) if np.isfinite(dif).any() else None,
                        }
    np.savez_compressed(out / f"{name}.npz", **details)
    return subsets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prior_input", type=Path)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    catalog, genes, matrices = load_libraries(args.prior_input)
    scores = {}
    for source, target in (("dense", "pilot"), ("pilot", "dense")):
        name = f"{source}_to_{target}"
        selected, hist, _, _ = representation(matrices, catalog, source)
        origin = aggregate(hist, catalog, source, "Dox", 8)
        direction = np.stack([aggregate(hist, catalog, source, a, 12) - origin for a in ACTIONS])
        axes = direction / np.sum(direction ** 2, axis=1, keepdims=True)
        with np.load(args.fitted / f"{name}.npz") as data:
            assert np.array_equal(data["independent_genes"], genes[selected][224:])
            scores[name] = score_modes(data, origin, axes, name, args.out)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
