"""Estimate donor-balanced static RNA geometry on the registered Tabula cells."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

atlas_id = "53d208b0-2cfd-4366-9866-c3c6114081bc"
corpus = Path("/root/autodl-tmp/lcw_corpora_20261204")
out = Path("runs/static_atlas")
out.mkdir(exist_ok=True, parents=True)

with np.load(corpus/"large/temporal/edges.npz", allow_pickle=False) as edges:
    train = edges["split"] == "train"
    genes = edges["feature_names"]
    seen = (edges["source_observed"][train] & edges["target_observed"][train]).all(0)
    assert str(edges["expression_unit"]) == "log1p_normalized"
    scale_counts = float(edges["normalization_target_sum"])
    origin = edges["source_x"][train]
    valid = edges["source_valid"][train]
    mean = (origin*valid[:,:,None]).sum(1)/valid.sum(1,keepdims=True)
    var = mean.var(0)
    del origin
    eligible = np.flatnonzero(seen)
    chosen = eligible[np.argsort(-var[eligible],kind="stable")[:320]]
    encoder_cols, score_cols = chosen[:192], chosen[192:320]
    temporal_donors = set(edges["source_canonical_donor_id"])
prefix = corpus/"large/static"/atlas_id
source = json.loads(prefix.with_suffix(".json").read_text())
with np.load(prefix.with_suffix(".npz"),allow_pickle=False) as index:
    raw_rows = index["cell_rows"]
    bags = index["donor"]
    assert not (set(bags)&temporal_donors)
    registered = raw_rows >= 0
    rows = raw_rows[registered]
    cell_donors = np.broadcast_to(bags[:,None],raw_rows.shape)[registered]
    np.testing.assert_equal(len(np.unique(rows)),len(rows))
    name, d_idx, donor_count = np.unique(cell_donors,return_inverse=True,return_counts=True)
    # Source feature order is explicit in the static panel TSV and need not equal temporal order.
    atlas_genes = np.loadtxt(corpus/"pilot/index/genes.tsv",dtype=str,delimiter="\t",skiprows=1,usecols=0)
    mapping = dict(zip(atlas_genes,index["columns"]))
    raw_cols = np.array([mapping[gene] for gene in genes[encoder_cols]])
with h5py.File(source["path"],"r") as atlas:
    source_genes=atlas["raw/var/_index"][raw_cols[np.argsort(raw_cols)]].astype(str)
    np.testing.assert_array_equal(source_genes,genes[encoder_cols][np.argsort(raw_cols)])
    population=atlas["raw/X"]
    ip=population["indptr"][:]
    row_register=np.full(len(ip)-1,-1,dtype=int)
    row_register[rows]=d_idx
    total=np.zeros(len(raw_cols))
    cross=np.zeros((len(raw_cols),len(raw_cols)))
    count=0
    for start in range(0,len(row_register),2500):
        stop=min(start+2500,len(row_register))
        cohort=row_register[start:stop]
        eligible=cohort>=0
        if not np.any(eligible):continue
        left,right=int(ip[start]),int(ip[stop])
        x=csr_matrix((population["data"][left:right],population["indices"][left:right],ip[start:stop+1]-left),
                     shape=(stop-start,int(population.attrs["shape"][1])))
        depth=np.asarray(x.sum(1)).ravel()[eligible]
        if np.any(depth<=0):
            raise ValueError("Registered source cells with no RNA counts")
        z=np.log1p(x[:,raw_cols].toarray()[eligible]*scale_counts/depth[:,None]).astype(float)
        w=1./(len(name)*donor_count[cohort[eligible]])
        total+=w@z
        cross+=z.T@(z*w[:,None])
        count+=len(z)
        if start%100000==0:
            print("Atlas cells processed",count,flush=True)
    assert count==len(rows)
cov=cross-np.outer(total,total)
np.savez_compressed(out/"geometry.npz",mean=total,cov=cov,encoder_cols=encoder_cols,score_cols=score_cols,genes=genes)
receipt=dict(cells=count,donors=len(name),donor_counts=dict(zip(name,donor_count.tolist())),atlas=atlas_id,
             expression_scale=scale_counts,input_genes=len(encoder_cols),disjoint_score_genes=len(score_cols))
(out/"summary.json").write_text(json.dumps(receipt,indent=2)+"\n")
