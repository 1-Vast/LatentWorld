"""Load the two public SUM-seq Figure 4 tables at the authors' pinned revision."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd


REPO = "https://archive.git.embl.org/grp-zaugg/sum-seq_analysis.git"
COMMIT = "dc77553fbee359f61713e5b900c1be50f6733576"
BLOBS = {
    "Figure4b_UMAP.tsv": "6b9bcf2a4b53d98ab879e9707d7d2b9087ff29fe",
    "Figure4c_AUCell_scores.tsv": "58d14fef68fde88d72c84e8617931c09402f5010",
}
PROGRAMS = ["iTreg", "Th2", "Th1", "Th17", "IFNB"]
HISTORIES = {"Th0", "Th1", "Th2", "Th17", "iTreg", "IFNb"}


def source_table(repo, name, **kwargs):
    path = f"Figure4/source_data/{name}"
    data = subprocess.check_output(["git", "-C", str(repo), "show", f"{COMMIT}:{path}"])
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != BLOBS[name]:
        raise ValueError(f"Unexpected Git blob for {path}: {blob}")
    return pd.read_csv(io.BytesIO(data), sep="\t", **kwargs)


def prepare(raw, out):
    raw.mkdir(parents=True, exist_ok=True)
    repo = raw / "sum-seq_analysis.git"
    if not repo.exists():
        subprocess.run(["git", "clone", "--bare", REPO, str(repo)], check=True)
    xy = ["wnnUMAP_1", "wnnUMAP_2"]
    labels = ["Condition", "Donor", "Tcell_subtype", "Timepoint", "Condition_simple"]
    meta = source_table(repo, "Figure4b_UMAP.tsv", usecols=xy + labels, dtype=str)
    long = source_table(repo, "Figure4c_AUCell_scores.tsv", dtype={c:str for c in xy})
    if set(long["condition"]) != set(PROGRAMS):
        raise ValueError("Published program axis changed")
    ranks = long.pivot(index="cell", columns="condition", values="value_geneset")[PROGRAMS]
    coords = long[["cell"] + xy].drop_duplicates().set_index("cell")
    if not coords.index.is_unique or len(meta) != len(ranks):
        raise ValueError("One coordinate or metadata record per nucleus is required")
    cells = ranks.index.to_numpy(dtype=str)
    obs = coords.loc[cells].copy()
    # Table b omits barcodes. Source-defined cell prefixes and both exact printed
    # UMAP coordinates match physical records. Coordinates never enter the panel.
    obs["Condition"] = [c.split("#", 1)[0] for c in cells]
    obs = obs.reset_index().merge(meta, on=["Condition"] + xy, how="left",
                                  sort=False, validate="one_to_one").set_index("cell").loc[cells]
    if obs[labels].isna().any().any():
        raise ValueError("Unmatched Figure 4c nucleus")
    donor = obs["Donor"]
    history = obs["Tcell_subtype"]
    time = obs["Timepoint"]
    if not (obs["Condition"] == history + "_" + time + "_" + donor).all():
        raise ValueError("Cell prefix and donor / history / stimulation labels disagree")
    if not (obs["Condition_simple"] == history + "_" + time).all():
        raise ValueError("Inconsistent author condition label")
    groups = obs.groupby(["Donor", "Tcell_subtype", "Timepoint"]).size()
    if (donor.nunique() != 3 or set(history) != HISTORIES or
            set(time) != {"5d", "5d4h"} or len(groups) != 36):
        raise ValueError("Incomplete donor × polarization × restimulation design")
    n = len(cells)
    rank = ranks.to_numpy(dtype=np.float64)
    if (not np.isfinite(rank).all() or (rank < 1).any() or (rank > n).any()
            or not np.allclose(rank.mean(axis=0), (n + 1) / 2, rtol=0, atol=1e-7)):
        raise ValueError("Expected pooled average-tie ranks, one rank per cell and program")
    score = 1. - (rank - 1.) / (n - 1.)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, score=score, rank=rank, program=np.array(PROGRAMS),
                        cell=cells, donor=donor.to_numpy(dtype=str),
                        history=history.to_numpy(dtype=str), time_label=time.to_numpy(dtype=str),
                        action=(time == "5d4h").to_numpy(dtype=np.int8))
    receipt = dict(repository=REPO, commit=COMMIT, git_blobs=BLOBS, nuclei=n,
                   program=PROGRAMS, samples={str(k):int(v) for k,v in obs["Condition"].value_counts().sort_index().items()},
                   hours_after_day5={"5d":4, "5d4h":4}, cut_measured=False,
                   readout="Five published pooled RNA program ranks (low rank indicates high AUCell).",
                   transform="score=1-(rank-1)/(N-1); public ranks include all donors and arms.")
    out.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.raw, args.out)
