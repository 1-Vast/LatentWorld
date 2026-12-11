"""Recalculate scores and check forecast identities against raw, independent rows."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("edges", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    summary = json.loads((a.out / "results.json").read_text())
    maximum = {"metrics": 0., "truth": 0., "jerber_identity": 0.}
    numbers = 0
    with np.load(a.edges) as data, np.load(a.out / "predictions.npz") as archive:
        targets, valid = data["target_x"], data["target_valid"]
        role, track = data["split"], data["trajectory_id"]
        donor, culture = data["source_canonical_donor_id"], data["group_id"]
        for labels in (donor, culture, track):
            for label in np.unique(labels):
                assert len(np.unique(role[labels == label])) == 1
        for key, rounds in summary["results"].items():
            study, tested, steps = key.split("_")
            idx = archive[study + "_global_edge_indices"][archive[key + "_indices"]]
            genes = archive[study + "_gene_indices"]
            assert np.all(role[idx] == tested)
            assert np.all(track[idx] == track[idx[:, :1]])
            assert np.array_equal(data["target_id"][idx[:, :-1]], data["source_id"][idx[:, 1:]])
            ids = idx[:, -1]
            y = np.stack([targets[i, valid[i]].astype(float).mean(0)[genes] for i in ids])
            maximum["truth"] = max(maximum["truth"], np.abs(y - archive[key + "_target"]).max())
            for r, record in rounds.items():
                forecast = archive[f"{key}_r{r}"]
                error = ((forecast - y) ** 2).mean(1)
                groups = {g: float(np.sqrt(error[culture[ids] == g].mean())) for g in np.unique(culture[ids])}
                donor_mean = np.mean([np.sqrt(error[donor[ids] == g].mean()) for g in np.unique(donor[ids])])
                diff = [donor_mean - record["donor_macro_rmse"], np.sqrt(error.mean()) - record["pooled_rmse"]]
                diff.extend(groups[g] - record["culture_rmse"][g] for g in groups)
                maximum["metrics"] = max(maximum["metrics"], np.abs(diff).max())
                numbers += len(diff)
                if study == "Jerber" and int(r) >= 26:
                    maximum["jerber_identity"] = max(maximum["jerber_identity"],
                                                      np.abs(forecast - archive[key + "_r23"]).max())
    assert maximum["metrics"] < 1e-7 and maximum["truth"] < 5e-7 and maximum["jerber_identity"] == 0
    print(json.dumps({"metrics_recomputed": numbers, "max_abs_error": maximum}, indent=2))


if __name__ == "__main__":
    main()
