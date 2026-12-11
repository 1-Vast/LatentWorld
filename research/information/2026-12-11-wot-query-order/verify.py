"""Independently replay stored compositions and challenge target-time leakage."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit import ACTIONS, FUTURE, evaluate, load_libraries


def check_fold(archive, definitions):
    errors = {"cut": 0.0, "forecast": 0.0, "score": 0.0, "stochastic": 0.0}
    visits = (1, 2, 4)
    decoder = archive["decoder"]
    modes = ("no_order", "order", "strong_order", "shuffled", "cut_update")
    for mode in modes:
        if mode == "cut_update":
            cut = archive["target_cut"]
        else:
            kernel = archive[f"prefix_{mode}"]
            errors["stochastic"] = max(errors["stochastic"], abs(kernel.sum(axis=1) - 1).max(),
                                       float(max(0, -kernel.min())))
            cut = kernel.T @ archive["target_start"]
            errors["cut"] = max(errors["cut"], abs(cut - archive[f"cached_{mode}"]).max())
        outputs = []
        for kernel in archive["tails"]:
            vector = cut.copy()
            for step in range(1, visits[-1] + 1):
                vector = kernel.T @ vector
                if step in visits:
                    outputs.append(decoder.T @ vector)
        errors["forecast"] = max(errors["forecast"],
                                 abs(np.array(outputs) - archive[f"prediction_{mode}"]).max())
    actual = archive["actual"][:, 64:]
    for method in definitions:
        estimated = archive[f"prediction_{method}"][:, 64:]
        residual = (estimated[3:] - estimated[:3]) - (actual[3:] - actual[:3])
        score = np.linalg.norm(residual.ravel()) / np.sqrt(residual.size)
        errors["score"] = max(errors["score"], abs(score - definitions[method]["held_rna"]["branch"]))
    assert max(errors.values()) < 1e-10
    return {key: float(value) for key, value in errors.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    catalog, genes, matrices = load_libraries(args.input)
    reference_scores = json.loads((args.reference / "scores.json").read_text())
    checks = {}
    for source, target in (("dense", "pilot"), ("pilot", "dense")):
        key = f"{source}_to_{target}"
        original = np.load(args.reference / f"{key}.npz")
        errors = check_fold(original, reference_scores[key]["scores"])
        changed = dict(matrices)
        selected = [s["sample"] for s in catalog
                    if s["run"] == target and s["action"] in ACTIONS and s["day"] in FUTURE]
        for sample in selected:
            changed[sample] = matrices[sample] * 0
        evaluate(catalog, genes, changed, source, target, args.out)
        poisoned = np.load(args.out / f"{key}.npz")
        assert not np.array_equal(original["actual"], poisoned["actual"])
        protected = set(original.files) - {"actual", "target_direction"}
        assert all(np.array_equal(original[k], poisoned[k]) for k in protected)
        checks[key] = {"protected_arrays": len(protected), "changed_target_libraries": len(selected),
                       "independent_replay_maxima": errors}
    (args.out / "verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
