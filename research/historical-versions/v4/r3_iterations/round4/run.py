"""R3 Round 4: graph controls and OT on anonymous endpoint distributions."""

import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent.parent / "r3_followup" / "LatentCellWorld_research_R3" / "research"
sys.dont_write_bytecode = True
sys.path.insert(0, str(RESEARCH))
from lcw_research.transport import balanced_sinkhorn, barycentric_projection


SIZE = 6
NODES = SIZE**2
SEEDS = tuple(range(4100, 4106))
TRAIN_SECTIONS = 12
TEST_SECTIONS = 8
EPSILONS = (0.5, 1.0, 3.0)
TOLERANCE = 1e-8
SCENARIOS = {"local_graph": 0.95, "composition_only": 0.0}
REGION = np.repeat(np.arange(SIZE), SIZE) // 2
TYPE = (np.indices((SIZE, SIZE)).sum(axis=0) % 2).ravel()
MASKS = tuple((REGION == region) & (TYPE == label) for region, label in product(range(3), range(2)))


def adjacency():
    graph = np.zeros((NODES, NODES), dtype=bool)
    for row, col in product(range(SIZE), repeat=2):
        origin = row * SIZE + col
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            graph[origin, ((row + dr) % SIZE) * SIZE + (col + dc) % SIZE] = True
    return graph


GRAPH = adjacency()
STRATA = np.column_stack(MASKS).astype(int)
NEIGHBOR_COUNTS = GRAPH @ STRATA
_, STRATUM_PROFILE = np.unique(
    np.column_stack((REGION, TYPE, NEIGHBOR_COUNTS)), axis=0, return_inverse=True,
)


@dataclass
class Section:
    features: dict
    endpoints: tuple
    source: np.ndarray
    # Used only for hidden-truth evaluation after fitting and constructing OT.
    hidden_permutations: tuple


def make_section(rng, graph_effect):
    permutation = np.arange(NODES)
    for label in (0, 1):
        mask = TYPE == label
        permutation[mask] = rng.permutation(permutation[mask])
    sham = GRAPH[np.ix_(permutation, permutation)]
    assert not np.array_equal(GRAPH, sham)
    assert np.array_equal(GRAPH.sum(axis=1), sham.sum(axis=1))
    assert np.array_equal(GRAPH @ np.eye(2)[TYPE], sham @ np.eye(2)[TYPE])
    permutation = np.arange(NODES)
    for profile in np.unique(STRATUM_PROFILE):
        mask = STRATUM_PROFILE == profile
        permutation[mask] = rng.permutation(permutation[mask])
    spatial_sham = GRAPH[np.ix_(permutation, permutation)]
    assert not np.array_equal(GRAPH, spatial_sham)
    assert np.array_equal(NEIGHBOR_COUNTS, spatial_sham @ STRATA)

    x = rng.normal(0, 0.65, NODES) + rng.normal(0, 0.9, 3)[REGION]
    x += rng.normal(0, 0.55, 2)[TYPE]
    composition = np.where(TYPE == 0, x[TYPE == 1].mean(), x[TYPE == 0].mean())
    background = np.column_stack((np.ones(NODES), x, TYPE))
    controlled = np.column_stack((background, composition))
    local = GRAPH @ x / 4 - composition
    rewired = sham @ x / 4 - composition
    spatial_rewired = spatial_sham @ x / 4 - composition
    assert np.allclose(STRATA.T @ local, STRATA.T @ spatial_rewired)
    y = controlled @ np.array([0.15, 0.6, 0.35, 0.5]) + graph_effect * local
    y += rng.normal(0, 0.08, NODES)
    unpaired = tuple(rng.permutation(mask.sum()) for mask in MASKS)
    return Section(
        {
            "state": background,
            "composition": controlled,
            "matched_shuffle": np.column_stack((controlled, rewired)),
            "stratum_matched_shuffle": np.column_stack((controlled, spatial_rewired)),
            "local_graph": np.column_stack((controlled, local)),
        },
        tuple(y[mask][p] for mask, p in zip(MASKS, unpaired)),
        x,
        unpaired,
    )


def fit(training, arm):
    design = np.stack([s.features[arm][m].mean(axis=0) for s in training for m in MASKS])
    means = np.array([y.mean() for s in training for y in s.endpoints])
    coefs, _, rank, _ = np.linalg.lstsq(design, means, rcond=None)
    assert rank == design.shape[1]
    return coefs


def w2(prediction, observed):
    return float(np.sqrt(np.mean((np.sort(prediction) - np.sort(observed)) ** 2)))


def score(section, fits, key):
    rows = []
    for arm, coefs in fits.items():
        prediction = section.features[arm] @ coefs
        stratum_mean_errors = [prediction[m].mean() - y.mean() for m, y in zip(MASKS, section.endpoints)]
        distance = [w2(prediction[m], y) for m, y in zip(MASKS, section.endpoints)]
        rows.append({
            **key,
            "arm": arm,
            "stratum_mean_rmse": float(np.sqrt(np.mean(np.square(stratum_mean_errors)))),
            "stratum_w2": float(np.mean(distance)),
        })
    return rows


def transport_score(section, graph_prediction, key):
    rows = []
    anchors = {"source_state": section.source, "graph_prediction": graph_prediction}
    for cost_name, epsilon in product(anchors, EPSILONS):
        stratum_scores = []
        for mask, y, hidden in zip(MASKS, section.endpoints, section.hidden_permutations):
            x = anchors[cost_name][mask]
            cost = (x[:, None] - y[None, :]) ** 2
            result = balanced_sinkhorn(cost, epsilon=epsilon, tolerance=TOLERANCE)
            barycenter = barycentric_projection(result, y[:, None])[:, 0]
            correct_columns = np.argsort(hidden)
            paired_y = y[correct_columns]
            projected_endpoint = result.plan.sum(axis=0)
            assert np.allclose(projected_endpoint, 1 / len(y), atol=TOLERANCE, rtol=0)
            stratum_scores.append([
                np.var(barycenter) / np.var(y),
                w2(barycenter, y),
                np.sqrt(np.mean((barycenter - paired_y) ** 2)),
                result.plan[np.arange(len(y)), correct_columns].sum(),
                result.max_marginal_error,
            ])
        values = np.mean(stratum_scores, axis=0)
        rows.append({
            **key,
            "cost": cost_name,
            "epsilon": epsilon,
            "barycenter_variance_ratio": float(values[0]),
            "barycenter_w2": float(values[1]),
            "hidden_pair_rmse": float(values[2]),
            "hidden_pair_mass": float(values[3]),
            "max_marginal_error": float(np.max(np.asarray(stratum_scores)[:, -1])),
        })
    return rows


def write_rows(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    scores, transport, coefficients = [], [], []
    for scenario, seed in product(SCENARIOS, SEEDS):
        train_stream, test_stream = np.random.SeedSequence(seed).spawn(2)
        train_rng, test_rng = map(np.random.default_rng, (train_stream, test_stream))
        training = [make_section(train_rng, SCENARIOS[scenario]) for _ in range(TRAIN_SECTIONS)]
        fits = {arm: fit(training, arm) for arm in training[0].features}
        coefficients.append({
            "scenario": scenario, "seed": seed, "coefs": {arm: x.tolist() for arm, x in fits.items()}
        })
        for unit in range(TEST_SECTIONS):
            section = make_section(test_rng, SCENARIOS[scenario])
            key = {"scenario": scenario, "seed": seed, "unit": unit}
            scores.extend(score(section, fits, key))
            prediction = section.features["local_graph"] @ fits["local_graph"]
            transport.extend(transport_score(section, prediction, key))
    graph_summary = []
    for scenario, arm in product(SCENARIOS, fits):
        group = [r for r in scores if (r["scenario"], r["arm"]) == (scenario, arm)]
        graph_summary.append({
            "scenario": scenario, "arm": arm, "units": len(group),
            **{k: float(np.mean([r[k] for r in group])) for k in ("stratum_mean_rmse", "stratum_w2")},
        })
    transport_summary = []
    for scenario, cost, epsilon in product(SCENARIOS, ("source_state", "graph_prediction"), EPSILONS):
        group = [
            r for r in transport
            if (r["scenario"], r["cost"], r["epsilon"]) == (scenario, cost, epsilon)
        ]
        measures = ("barycenter_variance_ratio", "barycenter_w2", "hidden_pair_rmse", "hidden_pair_mass")
        transport_summary.append({
            "scenario": scenario, "cost": cost, "epsilon": epsilon, "units": len(group),
            **{k: float(np.mean([r[k] for r in group])) for k in measures},
            "max_marginal_error": max(r["max_marginal_error"] for r in group),
        })
    assert len(scores) == 480 and len(transport) == 576
    assert max(r["max_marginal_error"] for r in transport) <= TOLERANCE
    assert all(0 <= r["barycenter_variance_ratio"] <= 1 + 1e-6 for r in transport)
    receipt = {
        "seeds": SEEDS, "train_sections_per_seed": TRAIN_SECTIONS,
        "test_sections_per_seed": TEST_SECTIONS, "true_graph_effects": SCENARIOS,
        "marginal_tolerance": TOLERANCE, "sham_preserves_nodewise_degree_and_neighbor_type_counts": True,
        "spatial_sham_preserves_nodewise_neighbor_stratum_counts": True,
        "spatial_sham_and_true_graph_have_equal_aggregate_design": True,
        "predictive_scores": graph_summary, "transport_scores": transport_summary,
        "train_coefficients": coefficients,
    }
    write_rows("unit_scores.csv", scores)
    write_rows("ot_unit_scores.csv", transport)
    (ROOT / "result.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
