"""Audit continuation at a second cut using frozen held-day first-entry fits."""

import argparse
import json
from pathlib import Path

import numpy as np
from first_entry import CUT, cKDTree, panel, read_panel, state, take_inputs, well_weights


LANDMARK = 4
STATES = ("level", "momentum", "root", "neutral")


def conditional_cdf(cdf):
    before = cdf[..., LANDMARK - 1, None]
    return (cdf[..., LANDMARK:] - before) / (1 - before)


def normalized(mass):
    total = mass.sum(axis=1, keepdims=True)
    assert np.all(total > 0)
    return mass / total


def score(prediction, truth, at_risk, arm, well):
    summaries = []
    for action in (0, 1):
        selected = (arm == action) & at_risk
        by_well = []
        for key in np.unique(well[selected]):
            mask = selected & (well == key)
            pred = prediction[mask, action]
            actual = truth[mask]
            by_well.append((np.mean((pred - actual) ** 2),
                            pred.mean(axis=0), actual.mean(axis=0)))
        summaries.append(tuple(np.mean(np.array(items), axis=0) for items in zip(*by_well)))
    left, right = summaries
    predicted_difference = right[1] - left[1]
    measured_difference = right[2] - left[2]
    return {
        "brier": float((left[0] + right[0]) / 2),
        "difference_rmse": float(np.sqrt(np.mean((predicted_difference - measured_difference) ** 2))),
        "predicted_final_arm_risks": [float(left[1][-1]), float(right[1][-1])],
        "observed_final_arm_risks": [float(left[2][-1]), float(right[2][-1])],
    }


def fit_table(train, archive):
    projection = {
        key[len("reference_"):]: archive[key]
        for key in archive.files if key.startswith("reference_")
    }
    early, current, observed, _, complete = panel(
        train, CUT, projection, cKDTree(projection["train_projection"])
    )
    reached = observed[complete] > archive["threshold"]
    event = np.argmax(np.column_stack([reached, np.ones(len(reached), dtype=bool)]), axis=1)
    selected = take_inputs(train, complete)
    weights = well_weights(selected) * len(event)
    counts = np.eye(reached.shape[1] + 1)[event] * weights[:, None]
    result = {}
    for name, column in zip(STATES, (None, 3, 4, 5)):
        auxiliary = None if column is None else archive[f"{name}_auxiliary"]
        size = len(archive[f"{name}_region"])
        for mode, features in (("open", early), ("updated", current)):
            bins = state(features[complete], archive["edges"], auxiliary, column)
            by_action = []
            for action in (0, 1):
                mask = selected["arm"] == action
                targets = counts[mask]
                prior = targets.sum(axis=0) + 1e-6
                prior /= prior.sum()
                table = np.broadcast_to(prior, (size, len(prior))).copy()
                np.add.at(table, bins[mask], targets)
                by_action.append(normalized(table))
            result[f"{mode}_{name}_table"] = np.stack(by_action, axis=1)
    return result


def audit(input_path, output_path, tables):
    data = np.load(input_path, allow_pickle=False)
    observed = data["hit"]
    at_risk = ~observed[:, LANDMARK - 1]
    arm, well = data["arm"], data["well"]
    truth = observed[:, LANDMARK:]
    forecasts = {name: conditional_cdf(data[name]) for name in ("stage", "open_direct", "updated_direct")}
    for name, table in tables.items():
        mode, state_name, _ = name.split("_")
        initial = data[f"{state_name}_early" if mode == "open" else f"updated_{state_name}_mass"]
        assert np.all(initial.max(axis=1) == 1) and np.all(initial.sum(axis=1) == 1)
        forecasts[name] = conditional_cdf(table[initial.argmax(axis=1)].cumsum(axis=-1)[..., :-1])
    errors = []
    for state in STATES:
        region = data[f"{state}_region"]
        for mode in ("open", "updated"):
            mass = data[f"{mode}_{state}_mass"]
            variants = {"survivor": [], "current_only": [], "reset": []}
            for kernel in data[f"{state}_kernels"]:
                killed = kernel * (~region)[None, :]
                unmarked = mass @ np.linalg.matrix_power(kernel, LANDMARK)
                kept = normalized(mass @ np.linalg.matrix_power(killed, LANDMARK))
                endpoint_low = normalized(unmarked * (~region))
                future = 1 - np.column_stack(
                    [np.linalg.matrix_power(killed, i).sum(axis=1) for i in range(1, truth.shape[1] + 1)]
                )
                variants["survivor"].append(kept @ future)
                variants["current_only"].append(endpoint_low @ future)
                variants["reset"].append(unmarked @ future)
            for name, values in variants.items():
                forecasts[f"{mode}_{state}_{name}"] = np.stack(values, axis=1)
            reference = conditional_cdf(data[f"{mode}_{state}"])
            errors.append(float(np.max(np.abs(forecasts[f"{mode}_{state}_survivor"] - reference))))
    assert max(errors) < 1e-11
    for prediction in forecasts.values():
        assert np.isfinite(prediction).all()
        assert np.min(prediction) > -1e-12 and np.max(prediction) < 1 + 1e-12
        assert np.min(np.diff(prediction, axis=-1)) > -1e-12
    np.savez_compressed(output_path / input_path.name, row=data["row"], arm=arm, well=well,
                        at_risk=at_risk, targets=truth, **forecasts)
    return {
        "eligible_complete_by_arm": [int(np.sum(arm == a)) for a in (0, 1)],
        "survivors_by_arm": [int(np.sum((arm == a) & at_risk)) for a in (0, 1)],
        "survivor_wells_by_arm": [int(len(np.unique(well[(arm == a) & at_risk]))) for a in (0, 1)],
        "conditional_replay_max_abs": max(errors),
        "scores": {name: score(p, truth, at_risk, arm, well) for name, p in forecasts.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    original = read_panel(args.panel / "dose10.npz")[0]
    results = {}
    for setting in ("main", "lower", "upper"):
        destination = args.out / setting
        destination.mkdir()
        results[setting] = {}
        for day in sorted(set(original["day"])):
            train = take_inputs(original, original["day"] != day)
            with np.load(args.source / setting / f"dose10_day{day}.npz") as fold:
                tables = fit_table(train, fold)
            np.savez_compressed(destination / f"tables_day{day}.npz", **tables)
            for dose in (10, 1):
                path = args.source / setting / f"dose{dose}_day{day}.npz"
                results[setting][path.stem] = audit(path, destination, tables)
        assert len(results[setting]) == 6
    (args.out / "scores.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
