"""Recompute saved RNA predictions and paired effects with independent grouping."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from prepare import digest, save


def by_culture(values, culture, trajectory):
    groups = defaultdict(lambda: defaultdict(list))
    for error, group, track in zip(values, culture, trajectory):
        groups[group][track].append(error)
    return {group: float(np.mean([np.mean(errors) for errors in tracks.values()]))
            for group, tracks in groups.items()}


def scores(npz, summary, manifest):
    score = json.loads(summary.read_text())
    frozen = json.loads(manifest.read_text())
    edges = {edge["edge_index"]: edge for edge in frozen["edges"]}
    results = {}
    worst = 0.
    with np.load(npz, allow_pickle=False) as z:
        role, matched = z["role"], z["matched"]
        target, source, observed = z["target"].astype(float), z["source"].astype(float), z["mask"]
        group, trajectory = z["culture"], z["trajectory"]
        edge_ids = z["edge"]
        components = np.array([edges[int(i)]["component"] for i in edge_ids])
        for key in ("current_swap", "history_swap"):
            for j, current in enumerate(edge_ids):
                query = edges[int(current)]
                match = z[key][:, j]
                for k in match[match >= 0]:
                    donor = edges[int(edge_ids[k])]
                    assert donor["role"] == query["role"]
                    assert donor["group_id"] != query["group_id"]
                    assert donor["source_canonical_donor_id"] != query["source_canonical_donor_id"]
                    assert donor["elapsed_hours"] == query["elapsed_hours"]
                    assert donor["source_time_hours"] == query["source_time_hours"]
                    assert donor["condition_id"] == query["condition_id"]
                    assert donor["background_id"] == query["background_id"]
        def mse(pred):
            return np.sum(np.where(observed, ((pred - source) - (target - source))**2, 0), axis=-1) / observed.sum(-1)
        for representation, assessments in score["results"].items():
            results[representation] = {}
            chosen = score["chosen_by_representation"][representation]
            own = mse(z[f"{representation}_{chosen}"])
            common = mse(z[f"{representation}_T1"])
            shuffled = mse(z[f"{representation}_{chosen}_swap"]).mean(0)
            for subset, summary in assessments.items():
                keep = (role == subset) & matched
                current = dict()
                for arm, stored in summary["metrics"].items():
                    error = mse(z[f"{representation}_{arm}"])
                    observed_error = np.array(list(by_culture(error[keep], group[keep], trajectory[keep]).values()))
                    got = math.sqrt(observed_error.mean())
                    worst = max(worst, abs(got - stored["delta_rmse"]))
                for study in sorted({g.split("/")[0] for g in group[keep]}):
                    sub = keep & np.char.startswith(group, study+"/")
                    own_g, common_g, swap_g = [
                        by_culture(err[sub], group[sub], trajectory[sub]) for err in (own, common, shuffled)
                    ]
                    entries = sorted(own_g)
                    component_id = {g: components[np.flatnonzero(sub & (group == g))[0]] for g in entries}
                    labels = sorted(set(component_id.values()))
                    comp_groups = [[g for g in entries if component_id[g] == label] for label in labels]
                    own_macro = np.mean(list(own_g.values()))
                    common_macro = np.mean(list(common_g.values()))
                    effect = lambda g: float(1 - math.sqrt(np.mean([own_g[i] for i in g]) /
                                                          np.mean([common_g[i] for i in g])))
                    sensitivity = {g: effect([h for h in entries if g != h]) for g in entries} if len(entries) > 1 else {}
                    intervals = None
                    if len(labels) > 1:
                        rng = np.random.default_rng(34)
                        draws = rng.integers(len(labels), size=(2000, len(labels)))
                        intervals = np.quantile([effect([g for j in row for g in comp_groups[j]]) for row in draws],
                                               [.025, .975]).tolist()
                    current[study] = dict(edges=int(sub.sum()), cultures=len(entries), components=len(labels),
                                         delta_rmse=math.sqrt(own_macro), common_delta_rmse=math.sqrt(common_macro),
                                         specific_r2=1-own_macro/common_macro,
                                         own_minus_swap_mse=float(np.mean(list(swap_g.values()))-own_macro),
                                         paired_improvement=effect(entries), bootstrap_ci95=intervals,
                                         leave_one_culture_out=sensitivity,
                                         groups={g: dict(own_delta_rmse=math.sqrt(own_g[g]), common_delta_rmse=math.sqrt(common_g[g]),
                                                  swap_delta_rmse=math.sqrt(swap_g[g])) for g in entries})
                results[representation][subset] = current
    assert worst < 2e-7, worst
    return dict(status="PASS", maximum_absolute_delta_rmse_difference=worst, npz_sha256=digest(npz),
                study_level=results, metric="Mean squared error within trajectory, then within culture, then sqrt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    record = scores(a.directory/"predictions.npz", a.directory/"scores.json", a.manifest)
    save(a.directory/"verify.json", record)
