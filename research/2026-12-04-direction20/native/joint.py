"""Retain stable latent directions only when their changes to a real endpoint help."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from run import LEVELS, cap, fold, geometry, groupscore, ridge


def assess(study,f,out,forward,x,true,base,group,donor,tr,va,te,index,j,l,error,ix,mean,scale,direction,base_cfg,swap):
    radial,alpha=base_cfg
    y=true[:,2]
    expected=ridge(x,error,tr,.5)-error[tr].mean(0)
    anchor=ridge(x,y,tr,alpha,radial)
    for g in np.unique(group[tr]):
        dest=tr[group[tr]==g]
        learn=tr[(group[tr]!=g)&(~np.isin(donor[tr],donor[dest]))]
        if len(learn)<2: raise ValueError("Insufficient independent fold")
        expected[dest]=(ridge(x,error,learn,.5)-error[learn].mean(0))[dest]
        anchor[dest]=ridge(x,y,learn,alpha,radial)[dest]
    white=np.linalg.solve(l,expected.T).T
    q=mean[ix]/scale[ix];q/=np.linalg.norm(q)
    w=1/scale[ix]
    components,borrowed=[],[]
    for i in range(len(x)):
        _,_,_,v,_,_=geometry(j[i,0,ix],j[i,1],w,q,l)
        if v.shape[1]!=2:raise ValueError("Expected two observable-risk directions in this panel")
        def split(m):
            vals=v.T@m
            vals=cap(vals)
            return (l@v*vals).T
        components.append(split(white[i]));borrowed.append(split(white[swap[i]]))
    moves=np.stack(components); others=np.stack(borrowed)
    lin=np.einsum("nyd,nkd->nky",j[:,1],moves)
    group_weights=np.array([1/np.sum(group[tr]==gg) for gg in group[tr]])
    residual=y[tr]-anchor[tr]
    energy=np.einsum("n,nky,nky->k",group_weights,lin[tr],lin[tr])
    def scale_for(diff):
        dot=np.einsum("n,ny,nky->k",group_weights,residual-diff,lin[tr])
        return (dot/np.maximum(energy,1e-12)).clip(0,1),float(np.clip(dot.sum()/max(energy.sum(),1e-12),0,1))
    movement=forward(direction)[:,1]-base[:,1]
    gamma,_=scale_for(np.zeros_like(residual)); gamma_joint,scalar=scale_for(movement[tr])
    combine=lambda g,m:np.einsum("k,nkd->nd",g,m)
    candidates={"direction":direction,"memory":combine(gamma,moves),"joint":direction+combine(gamma_joint,moves),
           "swapped":direction+combine(gamma_joint,others),"scalar":direction+scalar*moves.sum(1),
           "uncalibrated":direction+moves.sum(1),"reverse_direction":-direction}
    outp={"direct":anchor[te],"truth":y[te],"group":group[te],"rows":index[te]}
    pred_by_name={}; choices={}
    for name,change in candidates.items():
        preds=np.stack([anchor if strength==0 else anchor+(forward(strength*change)[:,1]-base[:,1])
                        for strength in LEVELS])
        best=int(np.argmin([groupscore(pred,y,group,va) for pred in preds]))
        choices[name]=best
        outp[name]=preds[best,te]
        pred_by_name[name]=preds
    for name in candidates:
        outp["matched_"+name]=pred_by_name[name][choices["joint"],te]
    np.savez_compressed(out/f"joint-{study}-{f}.npz",**outp)
    # Finite-step corrections and their fitted weights are remote experiment artifacts.
    np.savez_compressed(out/f"joint-fit-{study}-{f}.npz",gamma=gamma,gamma_joint=gamma_joint,scalar=scalar,
             test_move=moves[te],train_linear=lin[tr],train_residual=residual,train_energy=energy,
             choices=np.array(list(choices.values())),methods=list(choices))
    print(study,f,gamma_joint,choices["joint"],flush=True)


def score(out):
    result={}
    for s in ("cuomo","jerber"):
        rows=[dict(np.load(out/f"joint-{s}-{f}.npz")) for f in range(5)]
        x={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        g=x["group"];groups=np.unique(g)
        methods=[k for k in x if k not in ("truth","group","rows")]
        raw={n:np.array([np.sqrt(np.mean((x[n][g==h]-x["truth"][g==h])**2)) for h in groups]) for n in methods}
        result[s]={"groups":groups.tolist(),"scores":{n:float(v.mean()) for n,v in raw.items()},
            "matched_wins_direct":{n:int(np.sum(v<raw["direct"]-1e-10)) for n,v in raw.items()},
            "per_group":{n:v.tolist() for n,v in raw.items()},
            "gamma":[np.load(out/f"joint-fit-{s}-{f}.npz")["gamma_joint"].tolist() for f in range(5)]}
    (out.parent/"joint-scores.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False
    for study in ("cuomo","jerber"):
        for f in range(5):fold(study,f,args.out,assess)
    score(args.out)
