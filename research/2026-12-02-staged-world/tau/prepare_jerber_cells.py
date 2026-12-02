"""Extract matched untreated cell draws and all-cell population moments on the frozen panel."""

from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
DATA = RESEARCH.parent/"datatset"


def text_column(field):
    if isinstance(field,h5py.Dataset):
        return field.asstr()[:]
    categories=field["categories"].asstr()[:]
    codes=field["codes"][:]
    values=np.full(len(codes),"",dtype=object)
    values[codes>=0]=categories[codes[codes>=0]]
    return values


def main():
    panel = np.load(RESEARCH/"2026-12-01-partial-observation/intervals/jerber_means.npz")
    with h5py.File(DATA/"CELLxGENE Census/Tabula_Sapiens 2.0 _All Cells.h5ad") as f:
        mapping = dict(zip(text_column(f["raw/var/_index"]),text_column(f["raw/var/feature_name"])))
    with h5py.File(DATA/"Jerber 2021/all_timepoints_subsampled.h5") as f:
        lookup = {s:i for i,s in enumerate(f["var"][:]["index"].astype(str))}
        columns = [lookup[mapping[gene]] for gene in panel["gene"]]
        obs = f["obs"][:]
        def field(k):
            return f[f"uns/{k}_categories"].asstr()[:][obs[k]]
        eligible = field("treatment") == "NONE"
        day_map = {"D11":0,"D30":1,"D52":2}
        day = np.asarray([day_map[d] for d in field("time_point")])
        groups = {p:i for i,p in enumerate(zip(panel["donor"],panel["pool"]))}
        group = np.asarray([groups[p] for p in zip(field("donor_id"),field("pool_id"))])
        picked = np.full((len(groups),3,10),-1,int)
        rng = np.random.default_rng(832)
        for i in range(len(groups)):
            for j in range(3):
                ids = np.flatnonzero(eligible & (group==i) & (day==j))
                if len(ids)>=10:
                    picked[i,j] = rng.choice(ids,10,replace=False)
        position = np.full(len(obs),-1,int)
        keep = picked.ravel()>=0
        position[picked.ravel()[keep]] = np.flatnonzero(keep)
        draws = np.full((*picked.shape,len(columns)),np.nan,dtype=np.float32)
        counts = np.zeros((len(groups),3),int)
        sums = np.zeros((len(groups),3,len(columns)))
        sums_sq = np.zeros_like(sums)
        ptr = f["X/indptr"][:]
        for start in range(0,len(obs),2048):
            stop = min(len(obs),start+2048)
            use = eligible[start:stop]
            if not use.any():
                continue
            left,right = ptr[[start,stop]]
            block = csr_matrix((f["X/data"][left:right],f["X/indices"][left:right],ptr[start:stop+1]-left),
                               shape=(stop-start,len(lookup)))[use]
            total = np.asarray(block.sum(1),dtype=float).ravel()
            norm = np.log1p(block[:,columns].toarray()*(1e4/total)[:,None])
            idx = (group[start:stop][use],day[start:stop][use])
            np.add.at(sums,idx,norm)
            np.add.at(sums_sq,idx,norm**2)
            np.add.at(counts,idx,1)
            slot = position[start:stop][use]
            draws.reshape(-1,len(columns))[slot[slot>=0]] = norm[slot>=0]
    np.testing.assert_array_equal(counts,panel["counts"])
    means = sums/np.maximum(counts[...,None],1)
    present = counts>0
    np.testing.assert_allclose(means[present],panel["mean"][present],atol=1e-12,rtol=0)
    var = np.maximum(sums_sq/np.maximum(counts[...,None],1)-means**2,0.)
    np.savez_compressed(HERE/"Jerber-cell-panel.npz",draws=draws,var=var,indices=picked,counts=counts)


if __name__=="__main__":
    main()
