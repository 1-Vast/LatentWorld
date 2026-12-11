"""Check the natural fit path and endpoint label isolation at the historical checkpoint."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from e03_optimization import losses, modules


def array_digest(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def natural_single_batch(x, y, phase):
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    rows = rng.choice(len(x), 6, replace=False)
    batch = torch.tensor(x[rows], dtype=torch.float32)
    target = torch.tensor(y[rows], dtype=torch.float32)
    shift = torch.nn.functional.one_hot(torch.tensor(phase), num_classes=int(phase.max()) + 1)[rows].float()
    models = modules(8, 24, shift.shape[1])
    optimizer = torch.optim.Adam([param for model in models for param in model.parameters()], lr=0.01)
    with torch.no_grad():
        initial = float(losses(models, batch, target, shift, "response")[2])
    for _ in range(1000):
        optimizer.zero_grad()
        losses(models, batch, target, shift, "response")[2].backward()
        optimizer.step()
    with torch.no_grad():
        reconstruction, response, total = losses(models, batch, target, shift, "response")
    assert float(total) < initial * 0.01
    return {
        "batch_rows": rows.tolist(),
        "updates": 1000,
        "initial_objective": initial,
        "final_objective": float(total),
        "final_reconstruction_mse": float(reconstruction),
        "final_response_mse": float(response),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "state", "v4", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.prior / "code"), str(args.state / "code")]
    import probe

    source = args.v4 / "natural_proxy.py"
    spec = importlib.util.spec_from_file_location("historical_natural_proxy", source)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    budget = json.loads((args.v4 / "BUDGET.json").read_text())
    budget["seeds"] = [7]
    budget["temporal_label_fractions"] = [1.0]
    original_encode = frozen.encode_arms
    original_load = probe.load
    original_ridge = probe.Ridge
    original_score = probe.mean_losses
    records = {}

    for poison in (False, True):
        trace = {"encoder_inputs": [], "encoder_fits": [], "ridge_fits": [], "predictions": [], "scores": []}

        def load(path, include):
            manifest, populations, rows, clouds, masks = original_load(path, include)
            fit_populations = {row[side] for row in rows if row["role"] == "fit" for side in ("source_id", "target_id")}
            holdout_labels = {row["target_id"] for row in rows if row["role"] in ("development", "historical_dev")}
            assert fit_populations.isdisjoint(holdout_labels)
            trace["holdout_target_populations"] = len(holdout_labels)
            if poison:
                for label in holdout_labels:
                    clouds[label] = clouds[label] + 8
            return manifest, populations, rows, clouds, masks

        def encode(x, y, phase, seed, steps):
            trace["encoder_inputs"].append(array_digest(x, y, phase))
            if not poison:
                records["natural_single_batch"] = natural_single_batch(x, y, phase)
            for arm, model, metrics in original_encode(x, y, phase, seed, steps):
                trace["encoder_fits"].append(array_digest(*(p.detach().numpy() for p in model.parameters())))
                yield arm, model, metrics

        def ridge(features, target, groups, alpha, schedule_columns):
            fitted = original_ridge(features, target, groups, alpha, schedule_columns)
            trace["ridge_fits"].append(array_digest(features, target, groups, fitted.coef))
            return fitted

        def score(pred, target, mask):
            values = original_score(pred, target, mask)
            trace["predictions"].append(array_digest(pred, mask))
            trace["scores"].append(array_digest(values))
            return values

        probe.load = load
        probe.Ridge = ridge
        probe.mean_losses = score
        frozen.encode_arms = encode
        with TemporaryDirectory() as temporary:
            frozen.run(args.prior, args.state, Path(temporary) / "frozen_eval", budget)
        records["poisoned" if poison else "clean"] = trace

    clean, poisoned = records["clean"], records["poisoned"]
    checks = {
        key: clean[key] == poisoned[key]
        for key in ("encoder_inputs", "encoder_fits", "ridge_fits", "predictions")
    }
    assert all(checks.values())
    assert clean["scores"] != poisoned["scores"]
    report = {
        "checks": checks,
        "clean_and_poisoned_scores_differ": True,
        "changed_holdout_target_populations": poisoned["holdout_target_populations"],
        "endpoint_target_additive_offset": 8,
        "ridge_fit_calls": len(clean["ridge_fits"]),
        "scoring_calls": len(clean["scores"]),
        **records,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
