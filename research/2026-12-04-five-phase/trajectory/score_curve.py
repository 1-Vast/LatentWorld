"""Read individual immutable predictions, aggregate clone-weighted scores."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from train import ARCHIVE, HERE, MODELS, budget_ids
sys.path.insert(0,str(ARCHIVE))
from score import ridge, rmse, geomed, clone_interval, interaction_bootstrap


def metrics(components, truth):
    error=components-truth
    diffs=rmse(error[:,None]-error[None])
    return rmse(error), diffs.sum(1)/(len(diffs)-1), diffs


def main():
    data=np.load(ARCHIVE/"cells.npz")
    results={}
    paired={}
    budget_counts={}
    row_scores={}
    pair_errors={}
    for budget in (0,4,12):
        for fold in range(5):
            source,d4,d6=budget_ids(data,fold,budget)
            test=np.flatnonzero(data["fold"]==fold)
            good=np.flatnonzero((data["count"][test,3:5]>0).all(1))
            cmpl=np.flatnonzero((data["count"][test]>0).all(1))
            endpoint=data["target"][test[good],3:5]
            truth=endpoint[:,0]-endpoint[:,1]
            train=d6 if budget else d4
            off=3 if budget else 1
            contrast=data["target"][train,off]-data["target"][train,off+1]
            x=data["target"][train,0]
            xq=data["target"][test[good],0]
            base={"ridge":ridge(x,contrast,xq),
                  "common":np.broadcast_to(contrast.mean(0),truth.shape),
                  "geomed":np.broadcast_to(geomed(contrast),truth.shape)}
            budget_counts[str(fold)]={"origins":len(source),"single_step":len(d4),"all_trajectories":len(budget_ids(data,fold,12)[2]),
                                     "scored":len(good),"scored_complete":len(cmpl),"four_indices":budget_ids(data,fold,4)[2].tolist()}
            for seed in (71,103):
                buf=row_scores[budget,seed,fold]={}
                matrices=pair_errors[budget,seed,fold]={}
                def emit(name,contrast_pred):
                    rb,ri,mat=metrics(contrast_pred,truth)
                    buf[name+"/branch"]=rb
                    buf[name+"/interaction"]=ri
                    matrices[name]=mat
                for name,xpred in base.items():
                    emit(name,xpred)
                for name in MODELS:
                    tag=f"{fold}-{seed}-{budget}-{name}"
                    with np.load(HERE/"artifacts"/(tag+".npz")) as a:
                        assert np.array_equal(a["idx"],test)
                        np.testing.assert_array_equal(a["truth"],data["target"][test])
                        end=a["end"][good]
                        emit(name,end[:,0]-end[:,1])
                        buf[name+"/endpoint"]=rmse(end-endpoint).mean(1)
                        buf[name+"/complete_branch"]=rmse(a["end"][cmpl,0]-a["end"][cmpl,1]
                                                          -(data["target"][test[cmpl],3]-data["target"][test[cmpl],4]))
                        mid_good=np.flatnonzero((data["count"][test,1:3]>0).all(1))
                        miderr=(a["mid"][mid_good,0]-a["mid"][mid_good,1]
                                -(data["target"][test[mid_good],1]-data["target"][test[mid_good],2]))
                        buf[name+"/d4_branch"]=rmse(miderr)
                        if name=="direct":continue
                        skip=a["skip_mean"][good]
                        emit(name+"-skip",skip[:,0]-skip[:,1])
                        swap=a["swap"][good][:,good]
                        wrong=rmse(swap[:,:,0]-swap[:,:,1]-truth[:,None])
                        np.fill_diagonal(wrong,np.nan)
                        buf[name+"-swap/branch"]=np.nanmean(wrong,axis=1)
                        obs=a["restart"]
                        buf[name+"-restart/complete_branch"]=rmse(obs[:,0]-obs[:,1]
                                                 -(data["target"][test[cmpl],3]-data["target"][test[cmpl],4]))
                        if not budget:
                            alt=np.load(HERE/"artifacts"/(tag+"-reapply.npy"))[good]
                            emit(name+"-reapply",alt[:,0]-alt[:,1])
        keys=row_scores[budget,71,0]
        results[str(budget)]={k:float(np.mean(np.concatenate([
            (row_scores[budget,71,f][k]+row_scores[budget,103,f][k])/2 for f in range(5)]))) for k in keys}
    comps=[(12,"state",0,"state"),(4,"state",0,"state"),(12,"state",4,"state")]
    for b in (0,4,12):
        comps.extend((b,"state",b,m) for m in ("direct","ridge","common","state-skip","state-swap"))
        comps.extend((b,"both",b,m) for m in ("state","both-skip","both-swap"))
    comps.append((0,"state-reapply",0,"state"))
    for ba,ma,bb,mb in comps:
        name=f"{ba}:{ma} minus {bb}:{mb}"
        cmp=paired[name]={}
        for key in ("branch","interaction"):
            ka,kb=ma+"/"+key,mb+"/"+key
            if kb not in row_scores[bb,71,0]:continue
            by_fold=[np.mean([row_scores[ba,s,f][ka]-row_scores[bb,s,f][kb] for s in (71,103)],axis=0) for f in range(5)]
            val=clone_interval(np.concatenate(by_fold))
            if key=="interaction":
                tabs={f:{"diff":np.mean([pair_errors[ba,s,f][ma]-pair_errors[bb,s,f][mb]
                      for s in (71,103)],axis=0)} for f in range(5)}
                val["ci95"]=interaction_bootstrap(tabs,"diff")
            val["fold_means"]=[float(x.mean()) for x in by_fold]
            cmp[key]=val
    with (HERE/"scores.json").open("w") as f:
        json.dump(dict(counts=budget_counts,metrics=results,paired=paired),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
