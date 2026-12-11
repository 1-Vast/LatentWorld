"""Read the actual pinned Census source h5ad, including all-gene depth."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.sparse import csr_matrix

HERE=Path(__file__).resolve().parent
DATASET="60d5175f-f477-48b2-8396-ad76be2c3310"
path=HERE/(DATASET+".h5ad")
genes=[name.split("_")[0] for name in json.loads((HERE.parents[1]/"2026-12-01-predictive-state/panel.json").read_text())["features"]]


def values(node):
    if isinstance(node,h5py.Group):
        return node["categories"][:].astype(str)[node["codes"][:]]
    a=node[:]
    return a.astype(str) if a.dtype.kind in "OSU" else a


with h5py.File(path) as h:
    matrix=h["X"]
    raw=csr_matrix((matrix["data"][:],matrix["indices"][:],matrix["indptr"][:]),shape=tuple(matrix.attrs["shape"]))
    assert np.isfinite(raw.data).all() and (raw.data>=0).all() and np.allclose(raw.data,np.round(raw.data))
    features=values(h["var/_index"])
    selected=[list(features).index(gene) for gene in genes]
    depth=np.asarray(raw.sum(1)).ravel()
    primary=values(h["obs/is_primary_data"]).astype(bool)
    ids=np.flatnonzero(primary&(depth>0))
    ids=np.random.default_rng(832).permutation(ids)[:1888]
    expression=np.log1p(raw[ids][:,selected].toarray()/depth[ids,None]*1e4)
    barcodes=values(h["obs/_index"])[ids]
    np.savez_compressed(HERE/"census.npz",expression=expression,genes=genes,barcode=barcodes,
                        full_depth=depth[ids],dataset=np.repeat(DATASET,len(ids)))
    metadata={name:values(h["obs/"+name])[ids].astype(str).tolist()
              for name in ("assay","tissue","disease","donor_id")}
    receipt=dict(version="2025-11-08",dataset_id=DATASET,source_layer="X integer raw counts",
        source_url=f"https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/2025-11-08/h5ads/{DATASET}.h5ad",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_shape=list(raw.shape),cells=len(ids),
        sampling="seed832 without replacement among primary positive-depth observations",
        normalization="log1pCP10k denominator all 35477 source genes",metadata=metadata,
        title=h["uns/title"][()].decode(),citation=h["uns/citation"][()].decode(),
        domain="human normal breast Visium spots, not individual cells; different tissue/modality from Cuomo")
    (HERE/"census-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print({k:v for k,v in receipt.items() if k!="metadata"})
