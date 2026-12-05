"""Compute train-only input moments on the measured panel in sequential raw-CSR order."""
from pathlib import Path
import argparse
import json

import h5py
import numpy as np
from scipy.sparse import csr_matrix


def moments(folder, entry):
    out = folder / (entry["dataset_id"] + ".moments.npz")
    if out.exists():
        with np.load(out) as cached:
            if str(cached["index_sha256"]) == entry["index_sha256"]:
                return
    with np.load(folder/entry["index"]) as z:
        ids = z["cell_rows"][z["split"]=="train"]
        used = np.zeros(entry["source_rows"],bool)
        used[ids[ids>=0]] = True
        cols, rna = z["columns"],z["rna_columns"]
    measured=cols>=0
    sums=np.zeros(len(cols))
    squares=sums.copy()
    counts=measured.astype("int64")*used.sum()
    with h5py.File(entry["path"]) as f:
        mat=f[entry["layer"]]
        ptr=mat["indptr"][:]
        for start in range(0,len(used),512):
            stop=min(start+512,len(used))
            selected=used[start:stop]
            if not selected.any():
                continue
            a,b=ptr[[start,stop]]
            m=csr_matrix((mat["data"][a:b],mat["indices"][a:b],ptr[start:stop+1]-a),
                         shape=(stop-start,entry["source_genes"]))[selected]
            if (m.data < 0).any() or not np.isfinite(m.data).all() or (np.floor(m.data)!=m.data).any():
                raise ValueError("expected nonnegative raw counts")
            total=np.asarray(m[:,rna].sum(axis=1,dtype=np.float64)).ravel()
            if (total<=0).any():
                raise ValueError("empty RNA library")
            values=np.log1p(m[:,cols[measured]].toarray()*(10000/total[:,None])).astype("f4").astype("f8")
            sums[measured]+=values.sum(axis=0)
            squares[measured]+=(values*values).sum(axis=0)
    tmp=out.with_suffix(".part.npz")
    np.savez(tmp,index_sha256=entry["index_sha256"],sums=sums,squares=squares,counts=counts)
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    for path in sorted(a.folder.glob("*.json")):
        e=json.loads(path.read_text())
        if "dataset_id" in e:
            moments(a.folder,e)
            print(e["dataset_id"],flush=True)
