"""Verify functional rankings and quantify paired gains for the same physical compounds and backgrounds."""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
from gdsc import load_data

def metrics(y,p,b=3):
    n=len(y);b=min(b,n)
    if np.ptp(p)<1e-12:
        loss=np.mean([y[list(v)].min() for v in combinations(range(n),b)])-y.min()
        return np.array([loss,y.mean(),np.mean(y<=-1),y.mean()-y.min()])
    order=sorted(range(n),key=lambda j:(round(float(p[j]),12),j));sel=y[order[:b]]
    return np.array([sel.min()-y.min(),sel.mean(),np.mean(sel<=-1),y[order[0]]-y.min()])

def main():
    summary=json.loads(Path("mechanism-results.json").read_text());p=np.load("mechanism-predictions.npz")
    errors=[];counter=0
    for method,b in summary["primary"].items():
        for key,v in b["per_menu"].items():
            gt=p[key+"/gold"]
            if method=="amplitude fixed direction swapped":
                pred=np.stack([metrics(gt,s) for s in p[key+"/swaps"]]).mean(0)
            elif method=="one other target viability":pred=metrics(gt,p[key+"/other viability"])
            else:pred=metrics(gt,p[key+"/"+method])
            errors.append(float(max(abs(pred-v))));counter+=1
    gd=load_data();idx=np.flatnonzero(gd["ids"]=="ACH-000551").item()
    drug=np.array([np.flatnonzero(gd["chem"]==k)[0] for k in p["GDSC/keys"]]);probe=gd["y"][idx,drug]
    assert np.array_equal(p["GDSC/gold"],gd["y"][np.ix_(gd["test"],drug)],equal_nan=True)
    k562=[];stage=[];compat=0
    for n,gt in zip(p["GDSC/ids"],p["GDSC/gold"]):
        ok=np.isfinite(gt)
        if sum(ok)<3:continue
        for name,b in summary["external"].items():
            if "functional probe" in name or "other target viability" in name:continue
            if name=="amplitude fixed direction swapped":
                pred=np.stack([metrics(gt[ok],s[ok])[[0,1,3]] for s in p["GDSC/swap"]]).mean(0)
            else:pred=metrics(gt[ok],p["GDSC/"+name][ok])[[0,1,3]]
            errors.append(float(max(abs(pred-b["per_menu"][n]))));counter+=1
        valid=ok&np.isfinite(probe)
        if sum(valid)>=3 and gd["ids"][idx]!=n:
            k562.append(metrics(gt[valid],probe[valid])[[0,1,3]])
            stage.append(metrics(gt[valid],p["GDSC/activity and residual direction"][valid])[[0,1,3]])
            compat+=1
    pairs={}
    candidate="activity and residual direction";rng=np.random.default_rng(211)
    for name,out in (("PRISM","primary"),("GDSC","external")):
        profiles=summary[out];a=profiles[candidate]["per_menu"];summ={}
        for ref in ("activity only","64-gene raw KRR","raw KRR","raw extra trees","cell-cycle","amplitude fixed direction swapped"):
            b=profiles[ref]["per_menu"];dif=np.array([v[0]-b[k][0] for k,v in a.items()])
            summ[ref]=dict(win=int(sum(dif< -1e-12)),tie=int(sum(abs(dif)<=1e-12)),lose=int(sum(dif>1e-12)),difference=float(dif.mean()))
            if name=="GDSC":summ[ref]["conditional_background_bootstrap_95"]=np.quantile(rng.choice(dif,(4000,len(dif))).mean(1),[.025,.975]).tolist()
            else:
                summ[ref]["difference_by_cell"]={c:float(np.mean([v[0]-b[k][0] for k,v in a.items() if k.startswith(c+"/")])) for c in ("A549","MCF7")}
        pairs[name]=summ
    path=Path("audit.json")
    path.write_text(json.dumps(dict(recalculated=counter,max_metric_disagreement=max(errors),paired=pairs,
        same_K562_reference_functional_assay=dict(source="GDSC measured log IC50 in K562 for shared compounds",
            compounds=int(np.isfinite(probe).sum()),eligible_other_cell_lines=compat,actual_K562_functional=np.mean(k562,0).tolist(),
            candidate_same_menus=np.mean(stage,0).tolist())),indent=2))
    print(counter,max(errors),pairs["PRISM"]["activity only"],pairs["GDSC"]["activity only"])

if __name__=="__main__":main()
