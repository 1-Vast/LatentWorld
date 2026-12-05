"""Collect frozen short and validation-selected drug evaluations without selecting on them."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from paper_panel import ARCHIVE, fingerprint


def load(path):
    return json.loads(path.read_text())


def matched_types(kaggle):
    with (ARCHIVE/"official/published.tsv").open(newline="") as f:
        corr = {row["op"]:float(row["cor"]) for row in csv.DictReader(f)
                if row["DataSet"] == "KaggleCrossCell" and row["method"] == "scGen"}
    with Path("published-distance5000.csv").open(newline="") as f:
        loss = {(row["outSample"],row["perturb"]):float(row["performance"]) for row in csv.DictReader(f)
                if row["DataSet"] == "KaggleCrossCell" and row["method"] == "scGen" and row["metric"] == "mse"}
    by_type = {}
    own = kaggle["scores"]["5000"]["paired-natural"]["by_line"]
    for cell, result in own.items():
        actions = [a for c,a in loss if c == cell]
        assert len(actions) == result["n"]
        model_advantage = result["pcc_delta"]-np.mean([corr[a+"_"+cell] for a in actions])
        error_change = result["mse"]-np.mean([loss[cell,a] for a in actions])
        by_type[cell] = dict(conditions=len(actions),pcc_diff=float(model_advantage),mse_diff=float(error_change))
    def omit(held, metric):
        rows = [r for cell,r in by_type.items() if cell != held]
        return np.average([x[metric] for x in rows],weights=[x["conditions"] for x in rows])
    return dict(paired_minus_scgen_by_type=by_type,
                PCC_range_omitting_one_type=[float(v) for v in (min(omit(c,"pcc_diff") for c in by_type),
                                                               max(omit(c,"pcc_diff") for c in by_type))])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--native", type=Path, required=True)
    args = p.parse_args()
    root = args.native
    summary = {"source_checkpoint_selection":load(root/"selected/selection.json")}
    for label, drugs, weights, evaluated in (("short","kaggle-short-verified","run","early-eval"),
                                             ("selected","kaggle-selected","selected","final-eval")):
        path = Path(drugs)
        donor = load(path/"donor_contrast.json")
        for item in donor.values():
            for row in item["donor"].values():
                row.pop("pairs")
        (path/"donor_summary.json").write_text(json.dumps(donor,indent=2))
        kaggle = load(path/"scores.json")
        sci = load(root/evaluated/"results.json")
        summary[label] = dict(weights={},PBMC={},sciplex={},PBMC_verified={})
        summary[label]["paired_vs_published_scgen"] = matched_types(kaggle)
        for name in ("paired-natural","rna-natural","initial-natural","paired"):
            item = summary[label]
            item["weights"][name] = fingerprint(root/weights/(name+".pt"),"sha256")
            t = kaggle["scores"]["5000"][name]
            item["PBMC"][name] = dict(condition=t["overall"],type=t["equal_celltype"])
            item["PBMC_verified"][name] = kaggle["scores"]["verified"][name]["overall"]
            item["sciplex"][name] = {k:v for k,v in sci["sciplex"]["official"][name].items() if k in ("mse","pcc_delta")}
        audit = load(path/"verification.json")
        summary[label]["checks"] = dict(rows=audit["cells"],models=audit["methods"],
                                       maximum_mse_diff=max(r["MSE_max_abs"] for r in audit["rescored"].values()),
                                       maximum_pcc_diff=max(r["PCC_max_abs"] for r in audit["rescored"].values()),
                                       maximum_replay_diff=max(r["max_prediction_diff"] for r in audit["guarded_replay"].values()))
    Path("final-summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
