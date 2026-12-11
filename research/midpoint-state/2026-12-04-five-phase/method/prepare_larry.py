"""Convert the archived, independently reconstructed GSE140802 cells into panel v1."""
import argparse
from pathlib import Path

import numpy as np


def convert(source_path, dest_path, fold):
    with np.load(source_path, allow_pickle=False) as d:
        n, genes = len(d["ids"]), len(d["gene"])
        origin = np.full((n,int(d["count"][:,0].max()),genes),np.nan,np.float32)
        for i in range(n):
            cells = d["values"][(d["group"] == i) & (d["stage"] == 0)]
            origin[i,:len(cells)] = cells
        target = d["target"][:,1:].astype(np.float32)
        target[d["count"][:,1:] == 0] = np.nan
        paths = np.broadcast_to(np.eye(2,dtype=np.float32),(1,2,2,2)).copy()
        np.savez_compressed(dest_path, source=origin,target=target.reshape(n,2,2,genes),
            population_id=d["ids"].astype(str),split=np.where(d["fold"]==fold,"test","train"),
            protocol=np.zeros(n,np.int64),actions=paths,references=np.zeros_like(paths),
            hours=np.full((1,2,2),48.),events=np.array([[[1,1],[2,2]]]),
            gene_names=d["gene"],action_features=d["arms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cells",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("--fold",type=int,choices=range(5),default=0)
    a = p.parse_args()
    convert(a.cells,a.panel,a.fold)
