"""Real Census single-cell source read and calibrated-axis transfer audit."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from run import fit

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"2026-12-01-predictive-state"
genes=[name.split("_")[0] for name in json.loads((OLD/"panel.json").read_text())["features"]]
datasets={"liver_b":"0895c838-e550-48a3-a777-dbcd35d30272","tonsil":"00ff600e-6e2e-4d76-846f-0eec4f0ae417",
          "primary_liver":"0c9a8cfb-6649-4d52-b418-6d8e56bd7afe"}
def values(node):
    if isinstance(node,h5py.Group):
        return node["categories"][:].astype(str)[node["codes"][:]]
    a=node[:]
    return a.astype(str) if a.dtype.kind in "OSU" else a
original_genes=genes.copy()
parser=argparse.ArgumentParser()
parser.add_argument("--offline",action="store_true",help="Rebuild predictions from cached expression and source receipts")
args=parser.parse_args()
if args.offline:
    cached=np.load(HERE/"singlecell-inputs.npz")
    genes=cached["genes"].tolist()
    gene_indices=[original_genes.index(gene) for gene in genes]
    external={name:cached[name] for name in datasets}
    receipts=json.loads((HERE/"singlecell-source-receipts.json").read_text())
else:
    import h5py
    from scipy.sparse import csr_matrix
    original_genes=genes.copy()
    for identifier in datasets.values():
        with h5py.File(HERE/(identifier+".h5ad")) as h:
            present=set(values(h["raw/var/_index"]))
            genes=[gene for gene in genes if gene in present]
    gene_indices=[original_genes.index(gene) for gene in genes]
    external={}
    receipts=[]
    for name,identifier in datasets.items():
        path=HERE/(identifier+".h5ad")
        with h5py.File(path) as h:
            raw=h["raw/X"]
            matrix=csr_matrix((raw["data"][:],raw["indices"][:],raw["indptr"][:]),shape=tuple(raw.attrs["shape"]))
            assert np.allclose(matrix.data,np.round(matrix.data)) and (matrix.data>=0).all()
            features=values(h["raw/var/_index"])
            indices=[list(features).index(gene) for gene in genes]
            depth=np.asarray(matrix.sum(1)).ravel()
            primary=values(h["obs/is_primary_data"]).astype(bool)
            valid=(depth>0)&(primary if name=="primary_liver" else True)
            counts=matrix[valid][:,indices].toarray()
            external[name]=np.log1p(counts/depth[valid,None]*1e4)
            receipts.append(dict(name=name,dataset_id=identifier,cells=int(valid.sum()),raw_shape=list(matrix.shape),
                primary_cells=int(primary.sum()),census_membership=("official source h5ad, only primary rows selected" if name=="primary_liver" else "official source h5ad; secondary view, not primary Census matrix"),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),layer="raw/X",
                title=h["uns/title"][()].decode(),citation=h["uns/citation"][()].decode()))
    (HERE/"singlecell-source-receipts.json").write_text(json.dumps(receipts,indent=2)+"\n")
d=np.load(OLD/"panel.npz")
train=np.flatnonzero(d["labels"]=="train");test=np.flatnonzero(d["labels"]=="test")
x=d["draws"].mean(2).astype(float)[:,:,gene_indices];y=d["means"][:,:,gene_indices]
static=d["draws"][train,:2][:,:,:,gene_indices].reshape(-1,len(genes)).astype(float)
budget=min(len(v) for v in external.values())
sources={"cuomo":static,**external}
rows=[];predictions={}
for name,original in sources.items():
    sample=original[np.random.default_rng(832).permutation(len(original))[:budget]]
    center=sample.mean(0)
    basis=np.linalg.svd(sample-center,full_matrices=False)[2][:8].T
    for calibrated in (False,True):
        c=static.mean(0) if calibrated else center
        state=(x-c)@basis
        inputs=np.concatenate([np.column_stack([state[train,t],np.full(len(train),t)]) for t in (0,1)])
        targets=np.concatenate([state[train,t+1] for t in (0,1)])
        model=fit(inputs,targets)
        first=model(np.column_stack([state[test,0],np.zeros(len(test))]))
        for path,origin in (("open",first),("restart",state[test,1])):
            pred=model(np.column_stack([origin,np.ones(len(test))]))@basis.T+c
            # Calibrated version uses training stage2 complement mean so that
            # fixed static-domain offsets do not dominate the target readout.
            if calibrated:
                complement=y[train,2].mean(0)-c
                pred+=complement-(complement@basis)@basis.T
            key=f"{name}_{calibrated}_{path}";predictions[key]=pred
            for unit in np.unique(d["unit"][test]):
                use=d["unit"][test]==unit
                rows.append(dict(source=name,calibrated=calibrated,path=path,unit=str(unit),
                                 rmse=float(np.sqrt(np.mean((pred[use]-y[test,2][use])**2)))))
np.savez_compressed(HERE/"singlecell-inputs.npz",**external,genes=genes)
np.savez_compressed(HERE/"singlecell-predictions.npz",test_rows=test,**predictions)
result=dict(version="2025-11-08",budget=budget,datasets=receipts,rows=rows,
            calibration="Cuomo training static center and training stage2 mean complement, no test labels")
(HERE/"singlecell-results.json").write_text(json.dumps(result,indent=2)+"\n")
for name in sources:
    for cal in (False,True):
        print(name,cal,{p:float(np.mean([r["rmse"] for r in rows if r["source"]==name and r["calibrated"]==cal and r["path"]==p])) for p in ("open","restart")})
