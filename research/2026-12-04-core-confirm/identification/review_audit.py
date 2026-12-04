"""Recover held outcomes from actual clone counts, compare all external controls and replay."""
from pathlib import Path
import itertools
import json
import numpy as np
from lineage_control import SOURCE,fc
import biddy_lineage_review as bidder


def following(counts,indices):
    c=np.asarray(counts,float).copy()
    if c.sum()<len(indices): return None
    v=1.
    for j in indices:
        v*=c[j]/c.sum()
        c[j]-=1.
    return v


def target(counts,order):
    if len(counts)==1:
        plan=[(0,)*order]
    else:
        plan=[]
        for n in ([1] if order==2 else [1,2]):
            if counts[0].sum()>=n and counts[1].sum()>=order-n:
                plan.extend(sorted(set(itertools.permutations([0]*n+[1]*(order-n)))))
    k=len(counts[0]); out=np.zeros((k,)*order)
    for index in np.ndindex(out.shape):
        vals=[]
        for groups in plan:
            s=1.
            for arm in set(groups):
                s*=following(counts[arm],[j for f,j in zip(groups,index) if f==arm])
            vals.append(s)
        out[index]=sum(vals)/len(vals)
    return out


def comparison(y,z):
    delta=y-z
    draw=np.random.default_rng(5829).integers(len(y),size=(10000,len(y)))
    return [float(np.mean(y)),float(np.mean(z)),float(np.mean(delta)),
            *np.quantile(delta[draw].mean(1),[.025,.975]).tolist()]


def main():
    report={"counts_checked":{},"target_max_abs":0.,"replay_fields":0,"external_fixed":{}}
    panels=[(p,SOURCE,fc.ROOT) for p in ("M-csf","G-csf","CellTag")]
    for day in (9,12):
        for fold in range(5):
            folder=bidder.ROOT/f"d{day}-testing"
            panels.append((f"Biddy-D{day}-fold{fold}",folder,folder))
    groups={}
    for name,legacy,raw in panels:
        data=np.load(raw/(name+".npz"))
        folder=Path("repeat")
        new=np.load(name+"-review.npz")
        if (folder/(name+"-review.npz")).exists():
            rep=np.load(folder/(name+"-review.npz"))
            for key in new:
                assert np.array_equal(rep[key],new[key])
                report["replay_fields"]+=1
        index={g:i for i,g in enumerate(data["group"])}
        assert len(index)==len(data["group"])
        for order,suffix in ((2,"pred"),(3,"triple")):
            d=np.load(legacy/(name+"-"+suffix+".npz"))
            gs=d["group"]
            assert len(set(gs))==len(gs)
            assert not set(gs)&set(data["group"][data["split"]!="test"])
            new_g=new["groups" if order==2 else "test3"]
            assert np.array_equal(new_g,gs)
            groups[(name,order)]=set(gs)
            for g,y in zip(gs,d["y"]):
                i=index[g]
                origin=[data["rep"][i,0],data["rep"][i,1]] if "rep" in data else [np.rint(data["y"][i]*data["future_n"][i])]
                o=target(origin,order)
                report["target_max_abs"]=max(report["target_max_abs"],float(np.abs(o-y).max()))
            report["counts_checked"][f"{name}/{order}"]=len(gs)
    assert report["target_max_abs"]<2.e-7
    report["larry_shared_clones"]={str(o):len(groups["M-csf",o]&groups["G-csf",o]) for o in (2,3)}
    for day in (9,12):
        folder=bidder.ROOT/f"d{day}-testing"
        receipt={}
        for n,kind in ((2,"pairs"),(3,"triples")):
            direct=np.load(folder/("per-"+kind+".npz"))
            r_by_id={}
            for fold in range(5):
                name=f"Biddy-D{day}-fold{fold}"
                nw=np.load(name+"-review.npz")
                old=np.load(folder/(name+("-pred.npz" if n==2 else "-triple.npz")))
                prob=nw["pair" if n==2 else "triple"]
                loss=-(old["y"]*np.log(prob.clip(1e-14))).reshape(len(prob),-1).sum(1)
                r_by_id.update(dict(zip(old["group"],loss)))
            same=np.array([r_by_id[g] for g in direct["group"]])
            assert len(r_by_id)==len(same)
            chosen=direct["CellTag fixed cloud"]
            comps={k:comparison(chosen,direct[k]) for k in ("CellTag fixed uniform","uniform share" if n==2 else "triples-tuned DM",
                                                            "balanced empirical pairs" if n==2 else "pairwise max entropy","RNA direct joint")}
            comps["random intercept"]=comparison(chosen,same)
            receipt[kind]=comps
        report["external_fixed"][str(day)]=receipt
    Path("lineage-audit.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
