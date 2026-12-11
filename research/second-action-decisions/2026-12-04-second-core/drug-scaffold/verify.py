"""Independently score the archived recommendations and cells against recorded functional measurements."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from screen import Screen
from gdsc import load_data
from panel import BASE

def decision(y,p):
    n=len(y);b=min(3,n)
    if p is None or max(p)-min(p)<1e-12:
        sets=list(combinations(range(n),b))
        values=[min(y[i] for i in x) for x in sets]
        return np.array([np.mean(values)-min(y),np.mean(y),np.mean(y<=-1),np.mean(y)-min(y)])
    ids=sorted(range(n),key=lambda i:(round(float(p[i]),12),i))
    obs=y[ids[:b]]
    return np.array([min(obs)-min(y),sum(obs)/b,sum(obs<=-1)/b,y[ids[0]]-min(y)])

def verify_prism(folder):
    data=dict(np.load(folder/"screen.npz"));pred=np.load(folder/"screen-predictions.npz")
    out=json.loads((folder/"screen-results.json").read_text())["scores"]
    source=np.load(BASE/"panel.npz");lut={(c,k):float(v) for c,k,v in source["functional"]}
    y=np.array([lut[c,k] for c,k in zip(data["cell"],data["drug"])]);assert np.array_equal(y,data["y"])
    errors=[];count=0
    for config,methods in out.items():
        for method,record in methods.items():
            for key,v in record["menus"].items():
                ids=pred[config+"/"+key+"/index"];yp=y[ids]
                if method=="uniform random":val=decision(yp,None)
                else:
                    rows=pred[config+"/"+key+"/"+method]
                    if rows.ndim==1:rows=rows[None,:]
                    val=np.mean([decision(yp,row) for row in rows],0)
                errors.append(float(np.max(abs(val-v))));count+=1
    config="held scaffold and cell";fold=2;cell="A549";tr=np.flatnonzero((data["fold"]!=fold)&(data["cell"]!=cell))
    te=np.flatnonzero((data["fold"]==fold)&(data["cell"]==cell))
    changed=dict(data,y=data["y"].copy(),delta=data["delta"].copy())
    rng=np.random.default_rng(9531);changed["y"][te]=rng.normal(4,2,len(te));changed["delta"][te]=rng.normal(size=changed["delta"][te].shape)
    old=Screen(data);new=Screen(changed);leak=[];query={}
    for mode in ("strong direct","predicted RNA","predicted RNA and structure","observed RNA"):
        p=old.choose(tr,mode,cell);assert new.choose(tr,mode,cell)==p
        aa=old.predictions(tr,te,mode,*p);bb=new.predictions(tr,te,mode,*p);diff=float(np.max(abs(aa-bb)));query[mode]=diff
        if mode!="observed RNA":leak.append(diff)
    return dict(menus_scored=count,maximum_metric_difference=max(errors),mutated_test_drug_efficacy_and_post_RNA=query,
                open_model_max_test_label_effect=max(leak))

def gdsc_check(folder):
    d=load_data();z=json.loads((folder/"gdsc-results.json").read_text())["conditions"];agg={};errs=[]
    total=0
    for cond,result in z.items():
        p=np.load(folder/("gdsc-"+cond.split(",")[-1].strip().replace(" ","-")+".npz"));group={}
        for key in result["scores"]:
            per=defaultdict(list);folds={}
            for entry in p.files:
                if not entry.endswith("/gold"):continue
                fold=entry.split("/")[0];cells=p[fold+"/cell"];drugs=p[fold+"/drug"];y=p[entry]
                assert np.array_equal(d["y"][np.ix_(cells,drugs)],y,equal_nan=True)
                mat=np.zeros_like(y) if key=="uniform random" else p[fold+"/"+key]
                for i,c in enumerate(cells):
                    ok=np.isfinite(y[i]);yy=y[i,ok]
                    if len(yy)<3:continue
                    # GDSC primary metrics; its prespecified structure order resolves exact ties.
                    if key=="uniform random":
                        yy=np.sort(yy);n=len(yy);weights=np.array([(n-j-1)*(n-j-2)/2 for j in range(n-2)])
                        best=float(np.average(yy[:-2],weights=weights))-min(yy)
                    else:
                        ids=sorted(range(len(yy)),key=lambda j:(float(mat[i,ok][j]),j))[:3];best=min(yy[ids])-min(yy)
                    per[d["ids"][c]].append(best);total+=1
                    folds.setdefault(fold,[]).append(best)
            one={k:np.mean(v) for k,v in per.items()};expect=result["scores"][key]["per_background"]
            errs.extend(abs(v-expect[k][0]) for k,v in one.items());group[key]=dict(by_fold={f:float(np.mean(x)) for f,x in folds.items()},
                by_cell=one)
        actual=group["reporter and structure"]["by_cell"];base=group["strong direct"]["by_cell"]
        diff=np.array([v-base[k] for k,v in actual.items()]);boot=np.random.default_rng(923).choice(diff,(3000,len(diff))).mean(1)
        agg[cond]=dict(lower=int((diff< -1e-12).sum()),higher=int((diff>1e-12).sum()),tied=int((abs(diff)<=1e-12).sum()),
            mean_difference=float(np.mean(diff)),bootstrap_over_backgrounds_conditional_on_library=np.quantile(boot,[.025,.975]).tolist(),
            by_menu_fold={m:group[m]["by_fold"] for m in ("strong direct","reporter and structure","common action")})
    return dict(recalculated_recommendations=total,max_primary_metric_difference=float(max(errs)),fold_and_background=agg)

def main():
    c=Path("checked");r={"PRISM_64":verify_prism(c),"PRISM_formal":verify_prism(Path("formal")),"GDSC":gdsc_check(c)}
    files=["screen.npz","screen-predictions.npz","reference-predictions.npz","external-predictions.npz","gdsc-all-structural-candidates.npz","gdsc-observed.npz","gdsc-predicted.npz"]
    counted=0;changed={}
    for f in files:
        p=np.load(f);q=np.load(c/f);assert set(p.files)==set(q.files)
        deviations=[]
        for k in p.files:
            old=p[k];new=q[k]
            if np.issubdtype(old.dtype,np.number):
                if not np.allclose(old,new,equal_nan=True,rtol=0,atol=0):deviations.append(k)
            elif not np.array_equal(old,new):deviations.append(k)
            counted+=1
        if deviations:changed[f]=deviations
    r["independent_rerun"]=dict(arrays=counted,changed_after_constant_tie_policy=changed,
                                 deterministic_replay_same_policy="scored in checked directory")
    Path("verification.json").write_text(json.dumps(r,indent=2))
    print(r["PRISM_64"],r["GDSC"]["max_primary_metric_difference"],counted,{k:len(v) for k,v in changed.items()})

if __name__=="__main__":main()
