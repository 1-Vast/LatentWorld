"""Build fixed disjoint aliquots from the published cardiac replicate identifiers."""
import csv
import json
from pathlib import Path

import numpy as np

from gse175634_external import prepare

BASE = Path("/root/autodl-tmp")
SOURCE = BASE / "lw_state_007" / "20261208"
GEOMETRY = BASE / "lcw_rollout_supervision_20261211" / "runs/static_atlas/geometry.npz"


def main():
    axis = SOURCE / "e04/data/axis.tsv"
    (bags, measured, batch_of, schedule_of), audit = prepare(SOURCE / "external_gse175634", axis)
    with axis.open() as stream:
        position = {r["ensembl"]: int(r["index"]) for r in csv.DictReader(stream, delimiter="\t")}
    with np.load(GEOMETRY) as static:
        genes = static["genes"]
        source_input, source_output = static["encoder_cols"], static["score_cols"]
        a, b = (np.array([position.get(genes[k], -1) for k in ids]) for ids in (source_input, source_output))
        has_input, has_output = (np.array([(q >= 0 and measured[q]) for q in cols]) for cols in (a, b))
        covariance = static["cov"][np.ix_(has_input, has_input)]
        cols = np.r_[a[has_input], b[has_output]]
        input_genes, output_genes = genes[source_input[has_input]], genes[source_output[has_output]]
    assert len(np.unique(cols)) == len(cols)
    donors = sorted({s.split("/")[0] for s in batch_of})
    assert len(donors) == 19
    for d in donors:
        assert schedule_of[d+"/start1"] == 0 and schedule_of[d+"/start2"] == 1
        assert batch_of[d+"/start1"] == batch_of[d+"/start2"]
    samples = np.array([
        [[bags[d+f"/start{s}", t][:, cols].reshape(2, 32, -1).mean(1) for t in range(3)]
         for s in (1, 2)] for d in donors
    ])
    out = Path("runs") / "cardiac"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"aliquots.npz", samples=samples, covariance=covariance, donors=np.array(donors),
                        batch=np.array([batch_of[d+"/start2"] for d in donors]),
                        input_genes=input_genes, output_genes=output_genes)
    audit.update(input_genes=len(input_genes), output_genes=len(output_genes), cells_per_half=32)
    (out/"admission.json").write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    main()
