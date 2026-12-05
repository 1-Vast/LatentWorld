"""Reproduce the two frozen abstract evaluation experiments."""

from hashlib import sha256
from math import comb, pi, sqrt
from pathlib import Path
import argparse
import json
import platform
import sys
from types import SimpleNamespace

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parents[1]
sys.path.insert(0, str(PROJECT))

from estimators import estimable_contrasts, marginal_energy, v_energy
from src.world.evaluation import energy
from src.world.model import LatentWorld
from src.world.programs import ProgramProjector


def center(batch):
    return (batch - batch.mean(axis=-2, keepdims=True)) * sqrt(batch.shape[-2] / (batch.shape[-2] - 1))


def check_v5_sampling():
    raw = torch.arange(12, dtype=torch.float64).reshape(1, 6, 2)
    zero = torch.zeros_like(raw)
    anchor = torch.tensor([[0.3, -0.9]], dtype=raw.dtype)
    stub = SimpleNamespace(
        _condition=lambda *_: ({"mean": anchor, "baseline": zero, "delta_self": zero, "delta_neighbor": zero}, None),
        flow=SimpleNamespace(sample=lambda *args: raw),
        config=SimpleNamespace(center_samples=True),
        decode=lambda x: x,
    )
    actual = LatentWorld.forward(stub, {"valid": torch.ones(1, 6, dtype=torch.bool)}, None, n=6)["latent"]
    expected = center(raw.numpy()) + anchor.numpy()[:, None]
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=1e-14)
    target = torch.flip(raw[0], dims=(0,)) / 3
    np.testing.assert_allclose(v_energy(raw[0].numpy(), target.numpy()), energy(raw[0], target).item(), atol=3e-6)


def bernoulli_reference(n):
    p = 1 / 8
    values = np.arange(n)
    counts = np.array([comb(n - 1, int(k)) * p**k * (1 - p)**(n - 1 - k) for k in values])
    standard = np.array([0, 1])
    standard_weight = np.array([1 - p, p])
    centered_weight = np.concatenate(((1 - p) * counts, p * counts))
    centered = (np.repeat(standard, n) - (np.repeat(standard, n) + np.tile(values, 2)) / n) * sqrt(n / (n - 1)) + p

    def weighted_distance(a, w, b, v):
        return float(w @ np.abs(a[:, None] - b[None, :]) @ v)

    cross = weighted_distance(centered, centered_weight, standard, standard_weight)
    iid_internal = 2 * p * (1 - p)
    centered_internal = weighted_distance(centered, centered_weight, centered, centered_weight)
    expected_v_gap = 2 * (cross - iid_internal) - (sqrt(n / (n - 1)) - 1) * (1 - 1 / n) * iid_internal
    return expected_v_gap, 2 * cross - iid_internal - centered_internal


def paired_result(iid, centered, expected, seed, distribution, n, metric):
    difference = centered - iid
    gap = float(difference.mean())
    standard_error = float(difference.std(ddof=1) / sqrt(len(difference)))
    assert abs(gap - expected) <= 4 * standard_error, (seed, distribution, n, metric, gap, expected, standard_error)
    return {"seed": seed, "distribution": distribution, "points_per_prediction_batch": n, "metric": metric,
            "iid_mean": float(iid.mean()), "centered_mean": float(centered.mean()), "gap": gap,
            "gap_standard_error": standard_error, "reference_gap": expected}


def score_experiment(seed):
    rng = np.random.default_rng(seed)
    results = []
    for distribution in ("gaussian", "bernoulli"):
        for n in (2, 8, 24, 64):
            def draw(count):
                shape = (4096, count, 1)
                return rng.normal(size=shape) if distribution == "gaussian" else rng.binomial(1, 1 / 8, size=shape)

            first, second, target = (draw(count) for count in (n, n, 22))
            population_mean = 0 if distribution == "gaussian" else 1 / 8
            centered = [center(batch) + population_mean for batch in (first, second)]
            v_gap, marginal_gap = (
                ((1 - 1 / n) - sqrt(1 - 1 / n)) * 2 / sqrt(pi), 0
            ) if distribution == "gaussian" else bernoulli_reference(n)
            iid_v = (v_energy(first, target) + v_energy(second, target)) / 2
            centered_v = (v_energy(centered[0], target) + v_energy(centered[1], target)) / 2
            results.append(paired_result(iid_v, centered_v, v_gap, seed, distribution, n, "same_batch_v"))
            results.append(paired_result(marginal_energy(first, second, target),
                                         marginal_energy(centered[0], centered[1], target),
                                         marginal_gap, seed, distribution, n, "cross_batch_marginal"))
    return results


def panel_experiment(seed):
    rng = np.random.default_rng(seed)
    loadings = np.array([[.5, 0], [.25, .25], [0, .5], [.25, .25]])
    panels = np.array([[True, False, True, True], [True, True, True, False]])
    contrast, weights, common = estimable_contrasts(loadings, panels)
    assert contrast.shape == (2, 1)
    assert estimable_contrasts(np.eye(2), np.eye(2, dtype=bool))[0].shape == (2, 0)
    assert estimable_contrasts(loadings, np.ones_like(panels))[0].shape == (2, 2)
    repeated = np.column_stack((loadings, loadings[:, 0]))
    assert estimable_contrasts(repeated, panels)[0].shape == (3, 1)
    assert estimable_contrasts(repeated, np.ones_like(panels))[0].shape == (3, 2)
    assert estimable_contrasts(np.zeros_like(loadings), panels)[0].shape == (2, 0)
    complete = rng.normal(size=(256, len(loadings)))
    masks = panels[np.arange(len(complete)) % len(panels)]
    visible = np.where(masks, complete, np.nan)
    truth = complete @ loadings @ contrast
    estimable = np.where(masks, visible, 0) @ weights
    direct = visible[:, common] @ (loadings[common] @ contrast)
    projector = ProgramProjector(loadings)
    partial = projector(torch.from_numpy(visible), torch.from_numpy(masks))[0].numpy() @ contrast
    max_error = float(np.max(np.abs(estimable - truth)))
    direct_error = float(np.max(np.abs(estimable - direct)))
    partial_error = float(np.sqrt(np.mean((partial - truth) ** 2)))
    assert max_error < 1e-10 and direct_error < 1e-10 and partial_error > .05
    return {"seed": seed, "n_rows": len(complete), "shared_dimension": contrast.shape[1],
            "no_shared_dimension_case": 0, "complete_panel_dimension_case": 2,
            "rank_deficient_shared_dimension_case": 1, "constant_loading_dimension_case": 0,
            "contrast": contrast[:, 0].tolist(), "common_feature_mask": common.tolist(),
            "max_absolute_error_vs_complete": max_error, "max_absolute_error_vs_common_columns": direct_error,
            "partial_weight_renormalization_rmse": partial_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_v5_sampling()
    for prediction, target in ((np.ones((2, 1)), np.ones((1, 1))),
                               (np.ones((2, 1)), np.array([[np.nan], [0]])),
                               (np.ones((3, 1)), np.ones((2, 1)))):
        try:
            marginal_energy(np.ones((2, 1)), prediction, target)
        except ValueError:
            continue
        raise AssertionError("invalid batch was accepted")
    scores, panels = [], []
    for seed in (1701, 2903):
        scores.extend(score_experiment(seed))
        panels.append(panel_experiment(seed))
    input_paths = [STUDY / "protocol.md", Path(__file__), Path(__file__).with_name("estimators.py")]
    input_paths += [PROJECT / "src/world" / name for name in ("model.py", "evaluation.py", "programs.py")]
    receipt = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
               "trials_per_seed": 4096, "points_per_target_batch": 22, "v5_runtime_checks": True,
               "sha256": {str(path.relative_to(PROJECT)): sha256(path.read_bytes()).hexdigest() for path in input_paths},
               "energy": scores, "panels": panels}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
