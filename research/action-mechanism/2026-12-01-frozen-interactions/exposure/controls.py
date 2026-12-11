"""Within-well scatter of untreated 24h A549 cells on the frozen 256-gene axis."""
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WELLS = ROOT/"research/2026-12-01-supported-decisions/exposure/wells.npz"
RAW = ROOT/"datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad"


def categories(f, field):
    g = f[field]
    return np.asarray(pd.Categorical.from_codes(g["codes"][:], g["categories"].asstr()[:]), dtype=str)


def extract():
    with np.load(WELLS) as w:
        genes = w["genes"]
        expected = str(w["archive_sha256"])
        labels, means, counts = w["labels"], w["mean"], w["count"]
    with RAW.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    with h5py.File(RAW) as f:
        select = (categories(f,"obs/cell_line") == "A549") & (f["obs/time"][:] == 24)
        select &= np.char.lower(categories(f,"obs/perturbation")) == "control"
        rows = np.flatnonzero(select)
        ids, inv = np.unique(np.column_stack([categories(f,"obs/"+k)[rows] for k in ("replicate","plate","well")]),
                             return_inverse=True, axis=0)
        names = categories(f,"var/ensembl_id")
        columns = [np.flatnonzero(names==g).item() for g in genes]
        ptr = f["X/indptr"][:]
        ncols = int(f["X"].attrs["shape"][1])
        panel = np.empty((len(rows),len(genes)))
        for start in range(0,len(ptr)-1,2048):
            end = min(start+2048,len(ptr)-1)
            lo,hi = rows.searchsorted([start,end])
            if lo == hi:
                continue
            p,q = ptr[start],ptr[end]
            block = csr_matrix((f["X/data"][p:q], f["X/indices"][p:q], ptr[start:end+1]-p),shape=(end-start,ncols))
            chosen = block[rows[lo:hi]-start]
            depth = chosen.sum(axis=1,dtype=np.float64).A1
            assert depth.min()>0
            panel[lo:hi] = np.log1p(chosen[:,columns].toarray().astype(float)*10000/depth[:,None])
    groups, spectra, ncell = [], [], []
    for rep in sorted(set(ids[:,0])):
        scatter = np.zeros((len(genes),len(genes)))
        n = 0
        for i in np.flatnonzero(ids[:,0] == rep):
            sample = panel[inv==i]
            k = (labels[:,0]=="24.0") & (labels[:,1:4]==ids[i]).all(1) & (np.char.lower(labels[:,4])=="control")
            assert k.sum()==1 and counts[k].item()==len(sample)
            np.testing.assert_allclose(sample.mean(0),means[k][0],rtol=0,atol=2e-12)
            dif = sample-sample.mean(0)
            scatter += dif.T@dif
            n += len(sample)
        groups.append(rep)
        spectra.append(scatter/(n-(ids[:,0]==rep).sum()))
        ncell.append(n)
    np.savez_compressed(HERE/"controls.npz",cov=spectra,rep=groups,count=ncell,genes=genes,sha=expected)
    print(list(zip(groups,ncell)))


if __name__=="__main__":
    extract()
