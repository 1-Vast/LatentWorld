"""Use the released StageClock to test whether a stage-dependent update survives."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def ridge(a,b,w):
    # Zero residual maps to the stage reference. Stage means are fixed from fit groups.
    w = w / w.sum()
    a = a * np.sqrt(w)[:,None]
    b = b * np.sqrt(w)[:,None]
    penalty = max(1e-12, np.square(a).sum())
    return np.linalg.solve(a.T @ a + penalty*np.eye(a.shape[1]), a.T @ b)


def group_scores(pred, target, group):
    row = np.sqrt(np.mean((pred-target)**2,axis=-1))
    return {str(g):float(row[group==g].mean()) for g in np.unique(group)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core",type=Path,required=True)
    ap.add_argument("--panels",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    sys.path.insert(0,str(args.core))
    from src.world.physical_time import StageClock
    with np.load(args.panels) as f:
        x,split,group = (f["Cuomo_"+key] for key in ("x","split","group"))
    x=x.astype(float)
    hours=np.array([0.,24.,48.,72.])
    features=[f"axis_{i}" for i in range(x.shape[-1])]
    configs=[(retain,specific) for retain in (0.,.25,.5,.75,1.) for specific in (0.,.5,1.)
             if retain!=1 or specific==0]

    def score(fit,held,config,controls):
        tr, te=x[fit], x[held]
        groups=group[fit]
        weights=np.array([1/np.sum(groups==g) for g in groups])
        reference=np.average(tr,axis=0,weights=weights)
        r=tr-reference
        pooled=ridge(r[:,:-1].reshape(-1,x.shape[-1]),r[:,1:].reshape(-1,x.shape[-1]),np.repeat(weights,3))
        local=[ridge(r[:,s],r[:,s+1],weights) for s in range(3)]
        direct=[ridge(r[:,s],r[:,s+2],weights) for s in range(2)]
        rho,specific=config
        eye=np.eye(x.shape[-1])
        maps=[rho*eye+(1-rho)*((1-specific)*pooled+specific*m) for m in local]
        clock=StageClock.fit(tr,hours,feature_names=features,condition_id="Cuomo")
        source=np.concatenate([te[:,0],te[:,1]])
        target=np.concatenate([te[:,2],te[:,3]])
        middle=np.concatenate([te[:,1],te[:,2]])
        g=np.tile(group[held],2)
        actual=np.repeat([0,1],len(te))

        def encode(t,start):
            return (start,t.numpy()-reference[start])
        def step(st,dt):
            s,resid=st
            assert np.all(dt.numpy()==24.)
            return s+1,resid@maps[s]
        def decode(st,dest):
            s,resid=st
            assert s==dest
            return torch.from_numpy(reference[s]+resid)

        sched=clock.rollout(torch.from_numpy(source),[24.,24.],feature_names=features,
                            condition_id="Cuomo",encode=encode,step=step,decode=decode)
        mass=sched.probability.numpy() if torch.is_tensor(sched.probability) else sched.probability
        pred=sched.mean().numpy()[:,-1]
        loss=group_scores(pred,target,g)
        if not controls:
            return float(np.mean(list(loss.values())))
        weighted=lambda v:np.einsum("no,nog->ng",mass,np.stack(v,axis=1))
        first=[source-reference[s] for s in (0,1)]
        updates=[first[s]@maps[s]-first[s] for s in (0,1)]
        future=[reference[s+2]+(first[s]+updates[s])@maps[s+1] for s in (0,1)]
        np.testing.assert_allclose(weighted(future),pred)
        pp=dict(own=pred,uniform=np.mean(future,axis=0),
                common=weighted([np.broadcast_to(reference[s+2],source.shape) for s in (0,1)]),
                direct=weighted([reference[s+2]+first[s]@direct[s] for s in (0,1)]),
                carried_only=weighted([reference[s+2]+first[s]@maps[s+1] for s in (0,1)]),
                restart=weighted([reference[s+2]+(middle-reference[s+1])@maps[s+1] for s in (0,1)]))
        wrong=np.full(len(g),np.nan)
        for j in range(len(g)):
            peer=np.flatnonzero((g==g[j])&(actual==actual[j])&(np.arange(len(g))!=j))
            if len(peer):
                alt=sum(mass[j,s]*(reference[s+2]+(first[s][j]+updates[s][peer])@maps[s+1]) for s in (0,1))
                wrong[j]=np.sqrt(np.mean((alt-target[j])**2,axis=1)).mean()
        assert np.isfinite(wrong).all()
        scores={n:group_scores(v,target,g) for n,v in pp.items()}
        scores["swap_update"]={str(k):float(wrong[g==k].mean()) for k in np.unique(g)}
        return dict(groups=scores,macro={k:float(np.mean(list(v.values()))) for k,v in scores.items()},
                    candidate_origins=2,group_count=len(np.unique(g)),queries=len(g),
                    origin_accuracy=float((mass.argmax(1)==actual).mean())),dict(**pp,target=target,
                    posterior=mass,actual=actual,groups=g,swap_rmse=wrong)

    dev=[score(split=="train",split=="dev",c,False) for c in configs]
    win=int(np.argmin(dev))
    # Keep training-only anchors, fit and clock fixed across validation and test.
    result,data=score(split=="train",split=="test",configs[win],True)
    result.update(configs=configs,development=dev,selected=configs[win])
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"clock.npz",**data)
    (args.out/"clock.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result["macro"]))


if __name__=="__main__":
    main()
