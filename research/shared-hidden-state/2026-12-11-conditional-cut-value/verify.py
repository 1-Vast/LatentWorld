"""Reproduce forecasts and the primary independent-unit contrasts from archived fits."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np


HOURS = (0, 6, 12, 24, 48, 72)


def checked(actual, expected):
    delta = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
    assert delta <= 1e-11, delta
    return delta


def fish(directory):
    rows = json.loads((directory/"forecasts.json").read_text(encoding="utf-8"))
    scores = json.loads((directory/"scores.json").read_text(encoding="utf-8"))["scores"]
    count = 0
    maximum = 0.
    for budget, panels in rows.items():
        loss = {name: [] for name in scores[budget]}
        for row in panels:
            pred = row["predictions"]
            y = np.asarray(row["truth"])
            for name, fitted in row["detailed"].items():
                f = fitted["model"]
                anchor, eq = (np.asarray(f[k]) for k in ("anchor", "equilibrium"))
                half = anchor + (1.-np.sqrt(0.5))*(eq-anchor)
                end = half + (1.-np.sqrt(0.5))*(eq-half)
                maximum = max(maximum, checked(end, fitted["endpoint"]),
                              checked(end[:, 2]-end[:, 0], pred[f"{name}_flow"]),
                              checked(end[::-1, 2]-end[::-1, 0], pred[f"{name}_flow_swapped"]))
                count += 3
            for name, p in pred.items():
                loss[name].append(((p[0]-p[1])-(y[0]-y[1]))**2)
        for name, l2 in loss.items():
            maximum = max(maximum, checked(np.sqrt(np.mean(l2)), scores[budget][name]["difference_rmse"]))
            count += 1
    return {"checks": count, "max_difference": maximum}


def immune(directory):
    scores = json.loads((directory/"scores.json").read_text(encoding="utf-8"))
    count = 0
    maximum = 0.
    groups = {}
    for path in sorted(directory.glob("*.npz")):
        protocol, _ = path.stem.rsplit("_", 1)
        with np.load(path) as f:
            dt = np.subtract(np.take(HOURS, f["tick"]), np.take(HOURS, f["start"]))
            for label, mode, rate, state in (("action_rate", "basis", "conditional_rates", "encoded_origin"),
                                             ("query_flow", "future_basis", "future_rates", "encoded_future_origin")):
                basis = f[mode]
                z = f[state]
                factor = np.exp(-f[rate][None, :, :]*dt[:, None, None])
                estimate = f["reference"] + np.einsum("rsk,kg->rsg", factor*z, basis)
                maximum = max(maximum, checked(estimate, f[f"predictions_{label}"]))
                remaining = (f["truth"]-f["reference"])
                delta = remaining[:, 1]-remaining[:, 0]
                complement = delta - (delta@basis.T)@basis
                maximum = max(maximum, checked(np.mean(complement**2, axis=1),
                                               f[f"branch_projection_floor_mse_{label}"]))
                count += 2*len(dt)
            real = f["truth"][:, 1]-f["truth"][:, 0]
            for key in f.files:
                if key.startswith("predictions_"):
                    method = key[len("predictions_"):]
                    out = f[key]
                    mse = ((out[:, 1]-out[:, 0]-real)**2).mean(1)
                    for start, tick, loss in zip(f["start"], f["tick"], mse):
                        clock = f"{HOURS[start]}->{HOURS[tick]}"
                        groups.setdefault((protocol, clock, method), []).append(loss)
    for (protocol, clock, model), loss in groups.items():
        maximum = max(maximum, checked(np.sqrt(np.mean(loss)), scores[protocol][clock]["all"][model]["branch"]))
        count += 1
    return {"checks": count, "max_difference": maximum}


def emt(directory):
    scores = json.loads((directory/"scores.json").read_text(encoding="utf-8"))
    count = 0
    maximum = 0.
    for name, protocols in scores.items():
        for setting, cases in protocols.items():
            with np.load(directory/f"rep{name}_{setting}.npz") as f:
                for key, result in cases.items():
                    endpoints = f[f"predicted_{key}"]
                    diff = endpoints - f["actual"]
                    maximum = max(maximum, checked(np.linalg.norm(diff[:, 0]-diff[:, 1], axis=1)/np.sqrt(diff.shape[-1]),
                                                   result["branch"]))
                    count += 1
                    state_key = f"{key}_latent_cut"
                    if state_key not in f:
                        continue
                    model = "_".join(key.split("_", 2)[:2])
                    state = f[state_key]
                    rates, eq = f[f"{model}_rates"], f[f"{model}_equilibrium"]
                    fraction = np.exp(-rates)[:, None]
                    replay = np.broadcast_to(state, eq.shape).copy()
                    for days in range(1, 7):
                        replay = fraction*replay + (1-fraction)*eq
                        if days % 2 == 0:
                            basis = f"{model}_basis"
                            inspect = replay@f[basis] if basis in f else replay
                            maximum = max(maximum, checked(f["base"]+inspect, endpoints[days//2-1]))
                            count += 1
                    if "source_cut_effect" in result:
                        swap = f[f"predicted_{model}_source_cut"]
                        change = (endpoints-swap)
                        maximum = max(maximum, checked(np.sqrt(np.mean((change[:, 0]-change[:, 1])**2, axis=1)),
                                                       result["source_cut_effect"]))
                        count += 1
    return {"checks": count, "max_difference": maximum}


def cheng(source):
    with gzip.open(source, "rt") as stream:
        filtered = []
        for row in csv.DictReader(stream, delimiter="\t"):
            if "-UT-" not in row["sample_name"]:
                continue
            attrs = dict(item.split(";;", 1) for item in row["sample_attributes"].split("|") if ";;" in item)
            assert attrs["stimulus"] == "none"
            filtered.append((row["external_id"], attrs["timepoint"]))
    assert len(filtered) == 20
    real_zero = [run for run, hour in filtered if hour == "0"]
    assert len(real_zero) == 1
    return {"unstimulated_libraries": len(filtered), "hour_counts": Counter(hour for _, hour in filtered),
            "explicit_0h": real_zero}


if __name__ == "__main__":
    path = Path(sys.argv[1])
    print(json.dumps(dict(fish=fish(path/"primary"), donor_RNA=immune(path/"query_primary"),
                          switch_RNA=emt(path/"emt_primary"),
                          cheng_metadata=cheng(path.parent/"source"/"cheng_sra.tsv.gz")), indent=2))
