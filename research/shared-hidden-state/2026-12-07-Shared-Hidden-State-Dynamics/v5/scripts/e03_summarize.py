"""Independently aggregate the frozen endpoint scores within culture and trajectory."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean


METRICS = (
    "observed", "predicted", "common", "direct", "phase_state", "persistence_state",
    "swapped", "shared_recursive", "shared_direct", "shared_recursive_rank4", "midpoint_mse",
    "observed_energy", "observed_alignment", "predicted_energy", "predicted_alignment",
)


def grouped(rows, metric):
    cultures = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cultures[row["culture"]][row["trajectory"]].append(float(row[metric]))
    return mean(mean(mean(edges) for edges in trajectories.values()) for trajectories in cultures.values())


def summarize(scoring, baseline, progress):
    runs = defaultdict(list)
    exposure = {}
    for source, name in ((scoring, "gpu_scaling"), (baseline, "exact_cpu_100")):
        with source.open(newline="") as stream:
            for row in csv.DictReader(stream):
                for endpoint in ("observed", "predicted"):
                    identity = float(row["phase_state"]) + float(row[f"{endpoint}_energy"])
                    identity -= 2 * float(row[f"{endpoint}_alignment"])
                    assert math.isclose(identity, float(row[endpoint]), rel_tol=0, abs_tol=1e-12)
                key = (name, row["arm"], row["fraction"], row["role"])
                runs[key + (row["seed"],)].append(row)
                runs[key + ("all_seeds",)].append(row)
    for row in progress:
        exposure[row["tag"], str(row["seed"])] = row["objective_pre_update"]

    summaries = []
    for (name, arm, fraction, role, seed), rows in sorted(runs.items()):
        windows = {int(row["fit_windows"]) for row in rows}
        assert len(windows) == 1
        edges = {row["edge"] for row in rows}
        expected = {"development": 33, "historical_dev": 43}
        assert len(edges) == expected[role]
        assert len(rows) == len(edges) * (3 if seed == "all_seeds" else 1)
        row = dict(run=name, arm=arm, fraction=float(fraction), role=role, seed=seed,
                   heldout_edges=len(edges), fit_windows=windows.pop(),
                   state_train_objective=exposure.get((arm, seed), ""))
        values = {metric: grouped(rows, metric) for metric in METRICS}
        row.update({
            (metric + "_rmse" if metric not in ("midpoint_mse",) and not metric.endswith(("_alignment", "_energy")) else metric):
            (math.sqrt(value) if metric not in ("midpoint_mse",) and not metric.endswith(("_alignment", "_energy")) else value)
            for metric, value in values.items()
        })
        for endpoint in ("observed", "predicted"):
            denominator = math.sqrt(values["phase_state"] * values[f"{endpoint}_energy"])
            row[f"{endpoint}_correction_cosine"] = values[f"{endpoint}_alignment"] / denominator if denominator else ""
        summaries.append(row)

    for row in summaries:
        if row["arm"] != "pca" or row["run"] != "exact_cpu_100":
            continue
        comparison = {key: val for key, val in row.items() if key != "run"}
        assert dict(comparison, run="gpu_scaling") in summaries
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scoring", "baseline", "progress", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    progress = [json.loads(line) for line in args.progress.read_text().splitlines()]
    assert len(progress) == len({(row["seed"], row["tag"]) for row in progress}) == 3 * 8 * 4
    summaries = summarize(args.scoring, args.baseline, progress)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
