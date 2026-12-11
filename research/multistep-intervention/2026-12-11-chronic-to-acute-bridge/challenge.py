"""Check whether an already observed pretraining challenge carries repeatable branch information."""
import json
from pathlib import Path
import sys

import numpy as np

from bridge import archive,direct,fit,read_test


def check(panel,static,parent):
    names,platform,data,source,unit,genes=archive(panel,static)
    entries=json.loads((parent/"scores.json").read_text())["folds"]
    scores=[]
    poison={}
    for f in entries:
        if f["mode"]=="swap":
            continue
        test=np.array([np.flatnonzero(names==u)[0] for u in f["test"]])
        train=np.array([np.flatnonzero(names==u)[0] for u in f["train"]])
        strict=f["mode"]=="donor_and_route"
        w=fit(data[train],source,unit,strict)
        use=w["genes"]
        earlier=data[:,0,1,1:][...,use]-data[:,0,0,1:][...,use]
        previous=earlier[train]
        x=data[:,0,:,0][:,:,use].mean(1)
        retained=(0,) if strict else (0,1)
        observed=np.empty_like(previous)
        for t in retained:
            observed[:,t]=data[train,1,1,t+1][:,use]-data[train,1,0,t+1][:,use]
        if strict:
            observed[:,1]=previous[:,1]
        # In the strict case this is an additive baseline estimate from the legal pretraining split.
        pop=observed.mean(0)
        baseline=(x-x[train].mean(0))
        early_delta=earlier-previous.mean(0)
        predictor_ingredients=[baseline,early_delta[:,0],early_delta[:,1]]
        feats=np.concatenate([p/max(float(np.sqrt(np.mean(p[train]**2))),1e-8) for p in predictor_ingredients],axis=1)
        av=early_delta[train][:,retained]
        dv=(observed-pop)[:,retained]
        rho=float(np.clip(np.sum(av*dv)/max(np.sum(av*av),1e-12),0,1))
        forecast={"mean":np.broadcast_to(pop,(len(test),*pop.shape)).copy(),
                  "prior_unchanged":earlier[test],
                  "prior_mean_shift":pop+early_delta[test],
                  "prior_shared_retention":pop+rho*early_delta[test]}
        for tag in ("baseline_direct","challenge_direct"):
            a=baseline if tag=="baseline_direct" else feats
            p=forecast["mean"].copy()
            for t in retained:
                p[:,t]+=direct(a[train],observed[:,t]-pop[t],a[test],kernel=True)
            forecast[tag]=p
        y=data[test,1,1,1:][...,use]-data[test,1,0,1:][...,use]
        local={}
        for k,pred in forecast.items():
            e=(pred-y)[...,w["scoring"]]
            local[k]=dict(branch4=np.mean(e[:,1]**2,axis=1).tolist(),
                          branch_change=np.mean((e[:,1]-e[:,0])**2,axis=1).tolist())
        scores.append(dict(key=f["key"],mode=f["mode"],test=f["test"],shared_retention=rho,
                           scores=local))
        if f["test"]==["1"]:
            if strict:
                bad=data[train].copy()
                bad[:,1,1,2]=1000.
                changed=fit(bad,source,unit,strict)
                wanted=("genes","anchors","ops","rho")
                for k in wanted:
                    np.testing.assert_array_equal(w[k],changed[k])
                for k in w["bridges"]:
                    np.testing.assert_array_equal(w["bridges"][k],changed["bridges"][k])
                poison["forbidden_training_arrays"]=len(wanted)+len(w["bridges"])
            bad=data[test].copy()
            bad[:,1,:,1:]=1000.
            for kind,a,b in zip(("baseline","markers","restart"),
                                read_test(data[test],use,w["marker"]),read_test(bad,use,w["marker"])):
                np.testing.assert_array_equal(a,b)
            poison["future_target_input_blocks"]=3
            # A root open path depends only on the first block.
            bad[:,1,:,0]=1000.
            a=read_test(data[test],use,w["marker"])[0]
            b=read_test(bad,use,w["marker"])[0]
            np.testing.assert_array_equal(a,b)
            poison["open_held_baseline_blocks"]=1
    summary={}
    for mode in ("donor","platform","donor_and_route"):
        group=[r for r in scores if r["mode"]==mode]
        summary[mode]={m:{k:float(np.sqrt(np.mean([r["scores"][m][k][0] for r in group])))
                          for k in ("branch4","branch_change")} for m in group[0]["scores"]}
    return dict(summary=summary,folds=scores,poison=poison)


if __name__=="__main__":
    print(json.dumps(check(*(Path(x) for x in sys.argv[1:])),indent=2,allow_nan=False))
