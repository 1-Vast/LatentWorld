"""Read back held-out and training observations and verify both tiers independently."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    panel = pd.read_csv(args.root/"catalog/genes.tsv",sep="\t",dtype=str)
    expected = {}
    manifests = {}
    role_counts = {}
    for tier in ("pilot","large"):
        folder = args.root/tier/"temporal"
        m = pd.read_csv(folder/"cell_manifest.tsv.gz",sep="\t",dtype=str)
        manifests[tier] = m
        role_counts[tier] = {r:dict(donors=int(g.canonical_donor.nunique()),cultures=int(g.groupby(["study","culture"]).ngroups),
                                   populations=int(g.population_id.nunique()),cells=len(g))
                             for r,g in m.groupby("split")}
        with np.load(folder/"edges.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["feature_names"],panel.gene_id.to_numpy())
            splits = z["split"]
            for end in ("source","target"):
                ids = z[end+"_id"]
                first = {p:i for i,p in enumerate(ids)}
                measured = z[end+"_observed"]
                values = z[end+"_x"]
                valid = z[end+"_valid"]
                for (study,role), subset in m[m.population_id.isin(first)].groupby(["study","split"]):
                    # Sample a deterministic cell independently of its value. Include both ends and all roles.
                    cell = subset.sort_values(["cell_id","population_id"]).iloc[len(subset)//(2 if end=="source" else 3)]
                    row,i = first[cell.population_id],int(cell.position)
                    assert valid[row,i] and splits[row]==role
                    expected.setdefault((study,cell.cell_id),[]).append((values[row,i].copy(),measured[row].copy()))
    f_cells=manifests["large"].set_index(["study","cell_id"])
    p_cells=manifests["pilot"].set_index(["study","cell_id"])
    assert p_cells.index.is_unique and f_cells.index.is_unique
    assert p_cells.index.isin(f_cells.index).all()
    assert (f_cells.loc[p_cells.index,"split"]=="train").all()
    real = {}
    study = "Jerber"
    with h5py.File(args.data/"Jerber 2021/all_timepoints_subsampled.h5") as f:
        names=f["var"][:]["index"].astype(str).tolist()
        cells=f["obs"][:]["index"].astype(str)
        symbols=panel.gene_symbol.tolist()
        mask=np.array([names.count(s)==1 for s in symbols])
        mapped=np.array([names.index(s) for s in np.array(symbols)[mask]])
        for key in expected:
            if key[0]!=study:
                continue
            row=np.flatnonzero(cells==key[1]).item()
            a,b=f["X/indptr"][row:row+2]
            dense=np.bincount(f["X/indices"][a:b],weights=f["X/data"][a:b],minlength=len(names))
            vector=np.zeros(len(symbols))
            vector[mask]=np.log1p(10000*dense[mapped]/dense.sum())
            real[key]=(vector,mask)
    study="Cuomo"
    keys=[k for k in expected if k[0]==study]
    total=np.zeros(len(keys))
    raw=np.zeros((len(keys),len(panel)))
    mask=np.zeros(len(panel),bool)
    gmap={g:i for i,g in enumerate(panel.gene_id)}
    # Independent parser extracts only selected columns without allocating the full row matrix.
    with ZipFile(args.data/"Cuomo 2020/raw_counts.csv.zip") as z,z.open("raw_counts.csv") as stream:
        names=next(csv.reader([stream.readline().decode()]))[1:]
        wanted=np.array([names.index(k[1]) for k in keys])
        for line in stream:
            gene,tail=line.split(b",",1)
            ensg=gene.strip(b'"').decode().split("_",1)[0]
            if not ensg.startswith("ENSG"):
                continue
            parts=tail.split(b",")
            vals=np.array([float(parts[ix]) for ix in wanted])
            total+=vals
            if ensg in gmap:
                mask[gmap[ensg]]=True
                raw[:,gmap[ensg]]=vals
    for i,key in enumerate(keys):
        real[key]=(np.log1p(10000*raw[i]/total[i]),mask)
    discrepancy = {}
    for key,occurrences in expected.items():
        truth, observed = real[key]
        for vector, mask in occurrences:
            np.testing.assert_array_equal(mask,observed)
            err=float(np.abs(truth[mask]-vector[mask]).max())
            discrepancy[key[0]]=max(discrepancy.get(key[0],0.),err)
            assert err<2e-5 and (vector[~mask]==0).all(), (key,err)
    result=dict(cells_from_source=len(expected),vectors_verified=sum(map(len,expected.values())),by_role=role_counts,
                max_abs_error=discrepancy,pilot_cells_from_formal_train_only=True,
                input_genes=len(panel),all_test_and_validation_cultures_separate_within_tier=True)
    for cells in manifests.values():
        for identity in [["canonical_donor"],["study","culture"],["study","library_or_plate"]]:
            assert cells.groupby(identity).split.nunique().max()==1
    (args.root/"catalog/temporal_verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
