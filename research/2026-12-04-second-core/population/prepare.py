"""Materialize train-fitted RNA programs, quantiles, and full-gene means remotely."""
from pathlib import Path
import numpy as np

DATA=Path("/root/autodl-tmp/lcw_corpora_20261204/large/temporal/edges.npz")
LEVEL=np.array([.05,.15,.30,.50,.70,.85,.95])
NAX=12

def main():
    with np.load(DATA) as z:
        study,roles,ids=z["background_id"],z["split"],z["trajectory_id"]
        groups,donors=z["group_id"],z["source_canonical_donor_id"]
        t0=z["source_time_hours"]; t1=t0+z["elapsed_hours"]
        src,tgt=z["source_x"],z["target_x"]
        valid0,valid1=z["source_valid"],z["target_valid"]
        obs=z["source_observed"]
        for name in ("Cuomo","Jerber"):
            bag={}; groups_={}; roles_={}; donors_={}
            mask=obs[np.flatnonzero(study==name)[0]]
            assert np.all(obs[study==name]==mask)
            for i in np.where(study==name)[0]:
                for t,xx,keep in ((t0[i],src,valid0),(t1[i],tgt,valid1)):
                    k=(ids[i],int(t))
                    data=xx[i,keep[i]][:,mask]
                    if k in bag:
                        np.testing.assert_array_equal(bag[k],data)
                    else:
                        bag[k]=data
                        groups_[k]=groups[i]; roles_[k]=roles[i]; donors_[k]=donors[i]
            keys=sorted(bag)
            groups2=np.array([groups_[k] for k in keys]); role=np.array([roles_[k] for k in keys])
            donors2=np.array([donors_[k] for k in keys]); clock=np.array([k[1] for k in keys])
            rna=np.stack([bag[k].mean(0) for k in keys])
            # Equal group weight when computing the representation.
            tr=[k for k in keys if roles_[k]=="train"]
            base=np.stack([bag[k].mean(0) for k in tr]).mean(0)
            var=np.stack([((bag[k]-base)**2).mean(0) for k in tr]).mean(0)
            scale=np.maximum(var**.5,.15)
            a=np.vstack([(bag[k]-base)/scale/(len(bag[k])*len(tr))**.5 for k in tr])
            from scipy.linalg import eigh
            e,v=eigh(a.T@a,subset_by_index=(len(base)-NAX,len(base)-1))
            pcs=v[:,::-1]/np.sqrt(e[::-1])
            cells={k:(bag[k]-base)/scale@pcs for k in keys}
            q=np.stack([np.quantile(cells[k],LEVEL,axis=0).T for k in keys])
            grid=np.linspace(0,1,101)
            days=np.sort(np.unique(clock))
            ref=np.stack([np.mean([np.quantile(cells[k],grid,axis=0).T for k in tr if k[1]==t],axis=0) for t in days])
            # Each quantile follows the stage-specific pooled percentile coordinate.
            rank=np.empty_like(q)
            for i,t in enumerate(clock):
                r=ref[np.where(days==t)[0][0]]
                rank[i]=np.stack([np.interp(row,refaxis,grid) for row,refaxis in zip(q[i],r)])
            n=np.array([len(bag[k]) for k in keys])
            np.savez_compressed(name+"-features.npz",ids=np.array([k[0] for k in keys]),time=clock,
                                group=groups2,donor=donors2,split=role,mean=rna,q=q,
                                rank=rank,grid=grid,ref=ref,days=days,n=n,genes=z["feature_names"][mask],
                                pcs=pcs,raw_mean=base,raw_scale=scale)
            print(name,len(keys),len(tr),len(set(groups2)),q.shape,flush=True)

if __name__=="__main__":
    main()
