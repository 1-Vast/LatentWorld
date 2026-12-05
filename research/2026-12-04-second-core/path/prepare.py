from pathlib import Path
import hashlib
import numpy as np
import h5py
from scipy.sparse import csr_matrix


ROOT=Path("/root/autodl-tmp")


def formal():
    d=np.load(ROOT/"lcw_corpora_20261204/large/temporal/edges.npz")
    x=d["source_x"]
    y=d["target_x"]
    s=d["source_valid"]
    t=d["target_valid"]
    times=d["source_time_hours"]; dt=d["elapsed_hours"]
    traj=d["trajectory_id"]; phase=d["source_dataset_id"]
    for study,wanted in [("Cuomo",[0,24,48,72]),("Jerber",[264,720,1248])]:
        rows=np.flatnonzero(phase==study)
        mask=d["source_observed"][rows].all(0)&d["target_observed"][rows].all(0)
        bag=[]; sid=[]; groups=[]; roles=[]; ns=[]
        for u in np.unique(traj[rows]):
            who=rows[traj[rows]==u]
            order=who[np.argsort(times[who])]
            readings={int(times[i]): x[i,s[i]][:,mask] for i in order}
            readings.update({int(times[i]+dt[i]):y[i,t[i]][:,mask] for i in order})
            if set(wanted).issubset(readings):
                bag.append([readings[h].mean(0) for h in wanted])
                ns.append([len(readings[h]) for h in wanted])
                sid.append(u);groups.append(d["group_id"][order[0]]);roles.append(d["split"][order[0]])
        assert bag, (study, np.unique(times[rows]), np.unique(dt[rows]))
        np.savez_compressed(study+".npz",bag=bag,counts=ns,ids=sid,groups=groups,role=roles,time=wanted,
                            genes=d["feature_names"][mask])


def sparse(group):
    return csr_matrix((group["data"][:],group["indices"][:],group["indptr"][:]),shape=group.attrs["shape"])


def biddy():
    with h5py.File(ROOT/"lcw_core_transport.bwEjGOBH/biddy/data.h5ad") as h:
        obs=h["obs"]
        t=obs["__categories/time_info"][:].astype(str)[obs["time_info"][:]]
        c=sparse(h["obsm/X_clone_D0"])
        assert ((c!=0).sum(1).A.ravel()<=1).all()
        x=sparse(h["X"]).astype(float); x.data=np.log1p(x.data)
        genes=h["var/_index"][:].astype(str)
    # Read D0 ancestor identities only, no late fate or trajectory annotation.
    blocks=[]; sizes=[]
    days=[9,15,21,28]
    for day in days:
        k=t==f"Day{day}"
        cl=c[k].T
        n=np.asarray(cl.sum(1)).ravel()
        blocks.append((cl@x[k]).tocsr());sizes.append(n)
    counts=np.stack(sizes,axis=1)
    ids=np.flatnonzero((counts>0).all(1))
    # No expression-based preselection across the held-out ancestor folds.
    bag=np.stack([m[ids].toarray()/counts[ids,j,None] for j,m in enumerate(blocks)],axis=1)
    fold=np.array([int.from_bytes(hashlib.sha256(f"Biddy2018-D0-{g}".encode()).digest()[:8],"big")%5 for g in ids])
    np.savez_compressed("Biddy.npz",bag=bag.astype(np.float32),counts=counts[ids],ids=ids.astype(str),groups=ids.astype(str),fold=fold,genes=genes,time=np.array(days)*24)


if __name__=="__main__":
    formal(); biddy()
