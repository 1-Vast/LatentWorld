"""Compare RNA probes with genuine cell-line viability probes, counting in-vitro measurements explicitly."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata
from gdsc import load_data,score
from panel import assignment
from screen import choice

def pick_line(y,origins,train_drugs):
    a=y[np.ix_(origins,train_drugs)];counts=np.isfinite(a).sum(1);minimum=max(3,int(.75*counts.max()))
    baseline=np.nanmedian(a,0);quality=[]
    for i,row in enumerate(a):
        good=np.isfinite(row)&np.isfinite(baseline)
        if sum(good)<minimum:continue
        r=np.corrcoef(rankdata(row[good]),rankdata(baseline[good]))[0,1]
        quality.append((r,int(counts[i]),int(origins[i])))
    return [i for r,n,i in sorted(quality,reverse=True)[:2]]

def main():
    d=load_data();r=dict(np.load("screen.npz"));source={}
    # PRISM source and target are distinct cell backgrounds measured by the same independent functional screen.
    for c in np.unique(r["cell"]):
        other={k:v for k,v,g in zip(r["drug"],r["y"],r["cell"]) if g!=c}
        rows=[]
        for f in np.unique(r["fold"]):
            ix=(r["cell"]==c)&(r["fold"]==f);pred=[other[k] for k in r["drug"][ix]];rows.append(choice(r["y"][ix],np.asarray(pred)))
        source[c]=np.mean(rows,axis=0).tolist()
    out={"PRISM_one_other_measured_cell_line":source};bank={}
    for tag,te in (("all structural candidates",np.arange(len(d["chem"]))),("strict reporter overlap",np.flatnonzero(np.isin(d["chem"],r["drug"])))):
        fold=d["fold"][te] if len(te)>25 else assignment(d["sf"][te],3)
        fn="gdsc-all-structural-candidates.npz" if len(te)>25 else "gdsc-observed.npz"
        direct=np.load("checked/"+fn);sets={};utility={};reads={};details={}
        for f in np.unique(fold):
            ids=te[fold==f];train=te[fold!=f];refs=pick_line(d["y"],d["train"],train)
            cells=direct[str(f)+"/cell"];assert np.array_equal(direct[str(f)+"/drug"],ids)
            ref=d["y"][np.ix_(refs,ids)];both=np.isfinite(ref);common=direct[str(f)+"/strong direct"]
            for n in (1,2):
                # Direct predictions live in the native measured log IC50 units. Use them only where a reference read is missing.
                valid=both[:n].any(0);pred=common.copy()
                if valid.any():pred[:,valid]=np.nanmean(ref[:n,valid],0)
                key=str(n)+" reference viability probe(s)";reads.setdefault(key,0);reads[key]+=int(both[:n].sum())
                for j,c in enumerate(cells):
                    yy=d["y"][c,ids];ok=np.isfinite(yy)
                    if ok.sum()<3:continue
                    sets.setdefault(key,{}).setdefault(str(c),[]).append(score(yy[ok],pred[j,ok]))
                bank[tag+"/"+str(f)+"/"+key]=pred
            details[str(f)]=dict(reporter_depmap=d["ids"][refs].tolist(),held_chemicals=len(ids),coverage_per_reporter=both.sum(1).tolist())
        for k,z in sets.items():utility[k]=dict(mean=np.mean([np.mean(x,0) for x in z.values()],0).tolist(),cells=len(z),observed_reference_assays=reads[k])
        out[tag]=dict(metrics=["best of 3 regret","mean log IC50","top-1 regret"],results=utility,design=details)
    Path("functional-reference.json").write_text(json.dumps(out,indent=2));np.savez_compressed("functional-reference.npz",**bank)
    print(source,[(k,[(m,v['mean'][0]) for m,v in z['results'].items()]) for k,z in out.items() if "results" in z])

if __name__=="__main__":main()
