"""Check attribution of the apparent benefit to the correct pretreatment culture."""
from itertools import permutations, product
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from program import table


def run(devfile,goldfile):
    source=table()
    dev=np.load(devfile)
    meta=json.loads(Path("program-locked.json").read_text())
    tr,te=meta["development"],meta["test"]
    labels=dev["y"][:,[dev["pats"].tolist().index(p) for p in tr]]
    gold=np.load(goldfile)
    meds=gold["epi"].tolist()
    truth=gold["y"][:,[gold["pats"].tolist().index(p) for p in te]].transpose(1,0,2,3)
    tr_x=np.array([source[p][1:] for p in tr]);te_x=np.array([source[p][1:] for p in te])
    center=np.nanmean(labels,axis=1)
    coeff=tr_x.std(axis=0);a=(tr_x-tr_x.mean(axis=0))/coeff
    target=np.nan_to_num((labels-center[:,None]).transpose(1,0,2,3)).reshape(len(tr),-1)
    w=np.linalg.solve(a.T@a+len(tr)*np.eye(2),a.T@target)

    def predict(x):
        return center+(((x-tr_x.mean(axis=0))/coeff)@w).reshape(len(te),*center.shape)

    def score(arr):
        # Store the chosen primer and regrets for each fully measured second-drug menu.
        chosen=arr.argmax(axis=2)
        value=np.take_along_axis(truth,chosen[:,:,None,:],axis=2).squeeze(axis=2)
        valid=np.isfinite(truth).all(axis=2)
        regret=np.where(valid,np.nanmax(truth,axis=2)-value,np.nan)
        return np.nanmean(np.nanmean(regret,axis=2),axis=0), chosen, regret

    assert np.allclose(predict(te_x),np.load("program-locked.npz")["median and spread"])
    groups=[np.array([i for i,p in enumerate(te) if source[p][0]==b]) for b in sorted({source[p][0] for p in te})]
    perm_scores=[]
    for order in product(*[list(permutations(ix)) for ix in groups]):
        x=te_x.copy()
        for ix,assign in zip(groups,order):
            x[ix,1]=te_x[list(assign),1]
        perm_scores.append(score(predict(x))[0])
    own,chosen,err=score(predict(te_x))
    common=np.broadcast_to(center,(len(te),*center.shape))
    _,common_chosen,_=score(common)
    tests={}
    for k in ("cohort-mean-spread","batch-mean-spread","training-batch-mean-spread","training-batch-mean-both"):
        x=te_x.copy()
        for ix in groups:
            b=source[te[ix[0]]][0]; ids=[j for j,p in enumerate(tr) if source[p][0]==b]
            if k=="cohort-mean-spread": x[ix,1]=te_x[:,1].mean()
            elif k=="batch-mean-spread":x[ix,1]=te_x[ix,1].mean()
            elif k=="training-batch-mean-spread":x[ix,1]=tr_x[ids,1].mean()
            else:x[ix]=tr_x[ids].mean(axis=0)
        tests[k]=score(predict(x))[0].tolist()
    valid=np.isfinite(truth).all(axis=2)
    perm_scores=np.array(perm_scores)
    result={"n_within_batch_permutations":len(perm_scores),"proper":{"SBliss":own[0],"ECGain":own[1]},
            "permuted_mean":perm_scores.mean(axis=0).tolist(),"fraction_as_good":np.mean(perm_scores<=own+1e-12,axis=0).tolist(),
            "observed_changes_vs_common":np.sum((chosen!=common_chosen)&valid,axis=(0,2)).tolist(),"controls":tests,
            "menus":valid.sum(axis=(0,2)).tolist(),"groups":[[te[j] for j in ix] for ix in groups],
            "SBliss_selected":{p:[meds[j] for j in chosen[i,0]] for i,p in enumerate(te)}}
    Path("program-audit.json").write_text(json.dumps(result,indent=2));print(result)


if __name__=="__main__":
    import sys
    run(*sys.argv[1:3])
