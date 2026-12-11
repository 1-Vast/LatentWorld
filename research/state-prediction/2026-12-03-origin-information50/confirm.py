"""Frozen evaluation. Only the inner training units may select a local fallback."""
import hashlib, json, pickle, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from belief import Belief, energy, error
from develop import digest

OUT=Path("results");OUT.mkdir(exist_ok=True)
def groups_for(split_labels,ids):
    levels=sorted(set(split_labels))
    if len(levels)>1:return split_labels
    order=sorted(set(ids),key=lambda a:hashlib.sha256(("fold50"+str(a)).encode()).digest())
    return np.array([order.index(k)%4 for k in ids])
def prior_weights(batch):
    count=Counter(batch)
    return np.array([1/count[k] for k in batch])
def make_model(x,y,idx,batch):
    return Belief({k:t[idx] for k,t in x.items()},y[idx],prior_weights(batch[idx]))
def at(x,idx):return {k:v[idx] for k,v in x.items()}
def select(x,y,tr,ids,batch,simplex,lock):
    folds=groups_for(batch[tr],ids[tr])
    units=batch[tr] if len(set(batch[tr]))>1 else ids[tr]
    if len(set(units))<4:return "common",{"units":len(set(units))}
    metrics={k:np.empty(len(tr)) for k in ("common","belief","ridge")}
    for key in np.unique(folds):
        keep=folds!=key;fit,test=tr[keep],tr[~keep]
        m=make_model(x,y,fit,batch);q=at(x,test)
        metrics["common"][~keep]=error(m.common,y[test])
        metrics["belief"][~keep]=error(m.weights(q,len(test),lock["accepted"])@m.y,y[test])
        metrics["ridge"][~keep]=error(m.direct(q,lock["ridge"],simplex),y[test])
    qualified=["common"];stats={"units":len(set(units))}
    for k,v in metrics.items():
        gain=np.array([(metrics["common"]-v)[units==g].mean() for g in np.unique(units)])
        se=gain.std(ddof=1)/np.sqrt(len(gain))
        stats[k]=[float(gain.mean()),float(se)]
        if k!="common" and gain.mean()>se:qualified.append(k)
    return max(qualified,key=lambda k:stats[k][0]),stats

def score(panel,x,y,tr,te,ids,batch,simplex,lock,blocks):
    model=make_model(x,y,tr,batch); q=at(x,te); yt=y[te]; n=len(te)
    w=model.weights(q,n,lock["accepted"]); base=model.weights({},n,lock["accepted"])
    p={"common":base@model.y,"belief":w@model.y,"ridge":model.direct(q,lock["ridge"],simplex)}
    choice,inner=select(x,y,tr,ids,batch,simplex,lock);p["gate"]=p[choice]
    assert np.allclose(w.sum(1),1.) and np.min(w)>=0.
    np.testing.assert_allclose(base,np.broadcast_to(model.prior,base.shape),atol=1e-12)
    rng=np.random.default_rng(601)
    strata=np.unique(blocks[te]);eligible=np.array([sum(blocks[te]==g)>1 for g in blocks[te]])
    permutation=[]
    if eligible.any():
        for _ in range(100):
            wrong=np.arange(n)
            for g in strata:
                loc=np.flatnonzero(blocks[te]==g)
                if len(loc)>1:
                    cycle=rng.permutation(loc);wrong[cycle]=np.roll(cycle,1)
            permutation.append(wrong)
    mse={k:error(a,yt) for k,a in p.items()}
    se=energy(w,model.y,yt);uniform=energy(base,model.y,yt)
    ew={}
    if permutation:
        swapped=[float(error(p["belief"][perm][eligible],yt[eligible]).mean()) for perm in permutation]
        ew=dict(n=int(eligible.sum()),own=float(np.sqrt(mse["belief"][eligible].mean())),
                wrong=float(np.sqrt(np.mean(swapped))),swaps=len(swapped))
    delta=mse["common"]-mse["belief"]
    uncertainty=None
    if len(set(ids[te]))>=6:
        boot=np.mean(rng.choice(delta,(1000,len(delta)),replace=True),axis=1)
        uncertainty=np.quantile(boot,[.025,.975]).tolist()
    mse_ave={k:float(np.mean(v)) for k,v in mse.items()}
    result=dict(train=len(tr),test=n,rmse={k:float(np.sqrt(v)) for k,v in mse_ave.items()},
                mse_gain=float(delta.mean()),conditional_unit_bootstrap=uncertainty,
                energy={"common":float(uniform.mean()),"belief":float(se.mean())},swap=ew,
                gated_method=choice,inner=inner,unique_source=len(np.unique(np.column_stack(list(q.values())),axis=0)))
    np.savez_compressed(OUT/(panel+".npz"),truth=yt,train_future=model.y,ids=ids[te],groups_train=ids[tr],
                        weights=w,prior=base,energy=se,**p)
    with (OUT/(panel+".pkl")).open("wb") as f:pickle.dump(model,f)
    return result,model,w

def busch():
    root=Path("../lcw_midpoint_diagnosis100_20261203/results")
    co=json.loads((root/"cohort.json").read_text()); test=co["held"]
    data=np.load(root/"predictions.npz")
    y=np.stack([data["primary_mixed_"+i+"_0_common_truth"] for i in test])
    p=np.stack([data["primary_mixed_"+i+"_0_common"][0] for i in test])
    protocols=np.array([co["protocols"][i] for i in test]);loss=y.max(1)[:,None]-y
    floor=sum(loss[protocols==g].mean(0).min()*sum(protocols==g) for g in set(protocols))/len(y)
    def regret(yhat):return np.mean([d[np.isclose(k,k.max(),rtol=0,atol=1.e-9)].mean() for d,k in zip(loss,yhat)])
    same=[np.max(np.abs(data["primary_mixed_"+i+"_0_predicted"]-data["primary_mixed_"+i+"_0_matched_predicted_swap"])) for i in test]
    return dict(units=len(y),menus=y.shape[1],histories=len(set(protocols)),floor=float(floor),
                frozen_regret=float(regret(p)),max_source_swap=float(max(same)),
                measured_regret=float(regret([data["primary_mixed_"+i+"_0_measured"][0] for i in test])))
def main():
    assert digest("lock.json")==sys.argv[1]
    lock=json.loads(Path("lock.json").read_text())
    assert all(digest(k)==v for k,v in lock["code"].items()) and digest("PROTOCOL.md")==lock["protocol"]
    result={}
    for path in sorted(Path("panels").glob("*.npz")):
        name=path.stem;z=np.load(path,allow_pickle=False);y=z["y"];ids=z["group"].astype(str)
        tr=np.flatnonzero(z["split"]=="train");te=np.flatnonzero(z["split"]=="test")
        assert len(set(ids[tr])&set(ids[te]))==0
        batch=z["batch"] if "batch" in z else np.full(len(y),"single")
        simplex=name in ("G-csf","M-csf","CellTag")
        n=z["rna_n"] if "rna_n" in z else z["source_n"] if "source_n" in z else np.ones(len(y))
        blocks=np.minimum(n,3)
        x={"state":np.asarray(z["x"],float)}
        result[name],m,w=score(name,x,y,tr,te,ids,batch,simplex,lock,blocks)
        if name=="CellTag" or name.startswith("CD34_"):
            keep=z["atac_n"]>0 if "atac_n" in z else np.ones(len(y),bool)
            ft=tr[keep[tr]];tt=te[keep[te]]
            if not len(ft) or not len(tt):continue
            for prefix in ("state","atac","joint"):
                b=({"state":x["state"]} if prefix!="atac" else {})|({"atac":z["atac"]} if prefix!="state" else {})
                entry,mm,ww=score(name+"_"+prefix,b,y,ft,tt,ids,batch,simplex,lock,blocks)
                result[name+"_"+prefix]=entry
                if prefix=="joint" and len(tt)>1:
                    rng=np.random.default_rng(871);qq=at(b,tt);errs=[]
                    sizes=np.minimum(z["atac_n"][tt],3)
                    can=np.array([sum(sizes==k)>1 for k in sizes])
                    for _ in range(100):
                        perm=np.arange(len(tt))
                        for k in np.unique(sizes):
                            ix=rng.permutation(np.flatnonzero(sizes==k));perm[ix]=np.roll(ix,1)
                        weights=mm.weights(dict(qq,atac=qq["atac"][perm]),len(tt),lock["accepted"])
                        errs.append(error(weights@mm.y,y[tt])[can].mean())
                    entry["swap_atac"]={"n":int(can.sum()),"own":float(np.sqrt(error(ww@mm.y,y[tt])[can].mean())),"wrong":float(np.sqrt(np.mean(errs)))}
                    missing=dict(qq,atac=np.full_like(qq["atac"],np.nan))
                    no_atac=mm.weights({"state":qq["state"]},len(tt),lock["accepted"])
                    entry["missing_atac_max_difference"]=float(abs(mm.weights(missing,len(tt),lock["accepted"])-no_atac).max())
            if name=="CellTag":
                # Two early RNA halves and two later RNA sampling labels on the same clone.
                h=te[z["rna_n"][te]>=2];half=z["rna_half"][h];within=cdist(half[:,0],half[:,1],"euclidean")
                positive=within.diagonal();neg=[]
                for size in np.unique(np.minimum(z["rna_n"][h],4)):
                    loc=np.flatnonzero(np.minimum(z["rna_n"][h],4)==size)
                    if len(loc)>1:neg+=list(within[np.ix_(loc,loc)][~np.eye(len(loc),dtype=bool)])
                rep=z["rep"][te];good=(rep.sum(2)>0).all(1);probs=rep[good]/rep[good].sum(2,keepdims=True)
                result["repeat"]=dict(early_clone_n=len(h),early_half_distance=float(positive.mean()),other_half_distance=float(np.mean(neg)),
                                    late_two_labels_n=int(good.sum()),late_label_rmse=float(np.sqrt(np.mean((probs[:,0]-probs[:,1])**2))))
    result["Busch"]=busch()
    Path("summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("panels",len(result), "completed")
if __name__=="__main__":main()

