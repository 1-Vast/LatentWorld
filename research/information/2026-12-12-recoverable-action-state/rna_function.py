"""Recover a shared RNA state from an extra early time point and score sister assays."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from optical_rollin import projection


def ridge(x,y,penalty=.3):
    return np.linalg.solve(x.T@x+len(x)*penalty*np.eye(x.shape[1]),x.T@y)


def paired_loss(y,p):
    by_drug=(p[1]-p[0])-(y[1]-y[0])
    indices=np.triu_indices(y.shape[1],1)
    return np.mean(((by_drug[:,None]-by_drug[None,:])[indices])**2)


def assess(truth,pred):
    regret=[]
    for j in range(len(truth)):
        top=np.isclose(pred[j],pred[j].max(),rtol=0,atol=1e-12)
        regret.append(truth[j].max()-truth[j,top].mean())
    return np.mean(regret)


def fold(raw,outcome,train,held,design):
    mean=raw[train,:3].mean(0)
    z=raw[:,:3]-mean
    _,_,cols=np.linalg.svd(z[train].reshape(-1,z.shape[-1]),full_matrices=False)
    coords=z@cols[:2].T
    scale=np.maximum(coords[train].std((0,1)),1e-9)
    coords/=scale
    three=coords[train]
    base=ridge(three[:,:2].reshape(-1,2),three[:,1:].reshape(-1,2))
    X=coords[:,1]
    older=coords[:,0]
    y=coords[:,2]
    start=X@base
    target=y-start
    E=np.column_stack([X,older-X])
    early=ridge(E[train],target[train])
    recent=ridge(X[train],target[train])
    actual_cuts=coords[held,2]
    scores=outcome[:,:2].mean(-1)
    shared=outcome[train,:2].mean((0,3))
    function=ridge(three[:,1:3].reshape(-1,2),(scores[train]-shared).reshape(-1,scores.shape[-1]))
    gain=E[held]@early
    use=[]
    for g in train:
        others=train[train!=g]
        use.append((E[g:g+1]@ridge(E[others],target[others]))[0])
    p=np.stack(use)
    cov=(p-p.mean(0)).T@(p-p.mean(0))/len(p)
    H=function[:,design]-function[:,design].mean(1,keepdims=True)
    static=projection(cov,np.eye(2))
    task=projection(cov,H@H.T/len(design))
    wrong=np.column_stack([X[held],older[held[::-1]]-X[held]])
    cuts={"skip":X[held],"frozen":start[held],"latest_only":start[held]+X[held]@recent,
          "older_history":start[held]+gain,"older_swapped":start[held]+wrong@early,
          "static_rank1":start[held]+gain@static,"task_rank1":start[held]+gain@task,
          "observed_cut":actual_cuts}
    predicted={name:shared[1]+v@function for name,v in cuts.items()}
    predicted["common"]=np.broadcast_to(shared[1],(2,scores.shape[-1]))
    # High-dimensional paired RNA direct prediction; each observed time point has equal norm weight.
    earlier=z[:,0]
    latest=z[:,1]
    gram=np.zeros((len(raw),len(raw)))
    for field in (earlier,latest):
        gram+=.5*(field@field.T)/max(np.mean(np.sum(field[train]**2,axis=1)),1e-12)
    K=gram[np.ix_(train,train)]
    coeff=np.linalg.solve(K+.3*np.eye(len(train)),scores[train,1]-shared[1])
    predicted["same_information_direct"]=shared[1]+gram[np.ix_(held,train)]@coeff
    return cuts,predicted,actual_cuts


def run(inputs,out):
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for name in ("CHLA9","A673"):
        with np.load(inputs/f"{name}.npz",allow_pickle=False) as archive:
            rna=archive["rna"];outcome=archive["replicates"];lineage=archive["lineages"]
            drugs=archive["actions"]
        for held_items in itertools.combinations(range(len(rna)),2):
            held=np.array(held_items)
            train=np.setdiff1d(np.arange(len(rna)),held)
            for side in (0,1,2):
                design=np.flatnonzero(np.arange(len(drugs))%2==side%2)
                scoring=(np.arange(len(drugs)) if side==2 else
                         np.flatnonzero(np.arange(len(drugs))%2!=side))
                cuts,predictions,actual=fold(rna,outcome,train,held,design)
                truth=outcome[held,1][:,scoring].mean(-1)
                observed=outcome[held,1][:,scoring]
                arrays=dict(scoring=scoring,design=design,truth=truth,repeats=observed,actual_cut=actual)
                for model,pred in predictions.items():
                    future=pred[:,scoring]
                    # Count an alternate top choice only if all three technical reads agree.
                    winners=np.argmax(observed,axis=1)
                    unique=np.all((observed==observed.max(1,keepdims=True)).sum(1)==1,axis=1)
                    distinct=bool(unique.all() and np.all(winners==winners[:,:1]) and winners[0,0]!=winners[1,0])
                    success=bool(distinct and np.all(future.argmax(1)==winners[:,0]))
                    rows.append(dict(cohort=name,held="/".join(lineage[held]),side=side,
                                     model=model,drugs=len(scoring),double_mse=paired_loss(truth,future),
                                     regret=assess(truth,future),
                                     technical_repeat_regret=np.mean([assess(observed[:,:,k],future)
                                                                      for k in range(observed.shape[-1])]),
                                     true_switch=int(distinct),correct_switch=int(success),
                                     cut_mse=np.mean((cuts[model]-actual)**2) if model in cuts else ""))
                    arrays[model+"_pred"]=future
                    if model in cuts:
                        arrays[model+"_cut"]=cuts[model]
                np.savez_compressed(out/f"{name}_{'_'.join(lineage[held])}_{side}.npz",**arrays)
    with (out/"RNA_FUNCTION.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    run(args.input,args.output)
