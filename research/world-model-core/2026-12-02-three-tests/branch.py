"""Score measured branches, keeping endpoints, concurrent proxies and true intermediates distinct."""
import json
from pathlib import Path

import numpy as np
from codec import fit

ROOT=Path(__file__).resolve().parent


def cohort(data,train,query,actions):
    people=np.unique(data["donor"])
    idx={(d,a):i for i,(d,a) in enumerate(zip(data["donor"],data["action"]))}
    def values(a):
        return data["x"][[idx[d,a] for d in people]].astype(float)
    reference=values("No Tx")
    genes=np.argsort(-reference[train].var(0),kind="stable")[:512]
    proxy=reference[:,genes]
    true=values(actions[0])[:,genes]-values(actions[1])[:,genes]
    group=np.array([d[0]=="H" for d in people],int)
    mean=true[train].mean(0)
    noise=true[train].var(0,ddof=1).mean()/train.sum()
    shrink=max(0.,1-noise/max(np.mean(mean**2),1e-12))
    cohort_pred=np.stack([(mean+true[train & (group==g)].mean(0))/2 for g in group])
    direct=fit(group[train,None],true[train],1.)(group[:,None])
    # Both direct and two-arm fits receive the same recorded terminal reference.
    read=fit(proxy[train],true[train],1.)
    by_arm=[fit(proxy[train],values(a)[train][:,genes],1.) for a in actions]
    ids=np.where(query)[0]
    exchanged=[]
    for i in ids:
        other=np.flatnonzero((group==group[i]) & (np.arange(len(group))!=i) & query)
        if not len(other):
            other=np.flatnonzero((group==group[i]) & train)
        exchanged.append(read(proxy[other]).mean(0))
    predictions=dict(zero=np.zeros_like(true[ids]), mean=np.broadcast_to(mean,true[ids].shape),
                     shrink=np.broadcast_to(shrink*mean,true[ids].shape), cohort=cohort_pred[ids],
                     direct=direct[ids], proxy=read(proxy[ids]), proxy_separate=(by_arm[0](proxy[ids])-by_arm[1](proxy[ids])),
                     exchanged=np.stack(exchanged), wrong_action=-np.broadcast_to(mean,true[ids].shape))
    return dict(pred=predictions,truth=true[ids],donor=people[ids],probe=data["probe"][genes],shrink=shrink)


def compare(d):
    y=d["truth"]
    return {k:dict(rmse=np.sqrt(((p-y)**2).mean(-1)).tolist(), pred_rms=np.sqrt(np.mean(p*p,axis=-1)).tolist(),
                   cosine=(np.sum(p*y,axis=-1)/np.maximum(1e-12,np.linalg.norm(p,axis=-1)*np.linalg.norm(y,axis=-1))).tolist())
            for k,p in d["pred"].items()}


def wot(data):
    days=(9.,10.,12.)
    def val(batch,condition,day):
        ok=(data["batch"]==batch)&(data["condition"]==condition)&(data["days"]==day)
        assert ok.sum()==1
        return data["x"][ok][0]
    predictions={};truth=[]
    for test,train in (("C1","C2"),("C2","C1")):
        ori,mid=val(test,"Dox",6),val(test,"Dox",8)
        ro,rm=val(train,"Dox",6),val(train,"Dox",8)
        inferred=rm+.5*(ori-ro)
        for day in days:
            ends=[val(test,c,day) for c in ("2i","serum")]
            refs=[val(train,c,day) for c in ("2i","serum")]
            truth.append(ends[0]-ends[1])
            axes=[(r-rm)/max(1e-12,np.linalg.norm(r-rm)) for r in refs]
            def contrast(state):
                pred=[r+.5*np.dot(state-rm,v)*v for r,v in zip(refs,axes)]
                return pred[0]-pred[1]
            base=refs[0]-refs[1]
            direct=base+.25*(np.dot(ori-ro,axes[0])*axes[0]-np.dot(ori-ro,axes[1])*axes[1])
            arms=dict(zero=base*0, schedule=base, direct=direct, predicted_mid=contrast(inferred),
                      wrong_mid=contrast(rm), wrong_change=contrast(ori+rm-ro), measured_mid=contrast(mid))
            for k,v in arms.items():
                predictions.setdefault(k,[]).append(v)
    return dict(pred={k:np.stack(v) for k,v in predictions.items()},truth=np.stack(truth),
                donor=np.repeat(["C1","C2"],3),day=np.tile(days,2))


def main():
    results={}; arrays={}
    def add(name,d):
        results[name]=compare(d)
        for k,v in d.items():
            if k!="pred":
                arrays[name+"_"+k]=v
        for k,p in d["pred"].items():
            arrays[name+"_p_"+k]=p
    with np.load(ROOT/"donors.npz") as raw:
        data=dict(raw)
    people=np.unique(data["donor"])
    nums=np.array([int(k[1:]) for k in people])
    for pair,actions in (("primary",("IL4","IL10")),("alternative",("MP","AZM"))):
        for split,subset in (("dev",nums==4),("test",nums>=5)):
            add(pair+"_"+split,cohort(data,nums<=3,subset,actions))
        loo=[]
        for i in range(len(people)):
            mask=np.arange(len(people))==i
            loo.append(cohort(data,~mask,mask,actions))
        # Every fold has a separate feature panel. Scores stay within individual donors.
        add(pair+"_loo",dict(pred={k:np.concatenate([d["pred"][k] for d in loo]) for k in loo[0]["pred"]},
            truth=np.concatenate([d["truth"] for d in loo]),donor=people,probe=np.stack([d["probe"] for d in loo])))
    with np.load(ROOT/"wot.npz") as f:
        add("wot",wot(f))
    options=["mean","shrink","cohort","direct"]
    chosen=min(options,key=lambda k:np.mean(results["primary_dev"][k]["rmse"]))
    (ROOT/"branch.json").write_text(json.dumps(dict(chosen=chosen,scores=results),indent=2))
    np.savez_compressed(ROOT/"branch-pred.npz",**arrays)
    print("branch",chosen,{k:np.mean(v["rmse"]) for k,v in results["primary_test"].items()},flush=True)


if __name__=="__main__":
    main()
