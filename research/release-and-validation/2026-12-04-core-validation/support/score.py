"""Score unseen measured arms, keeping studies' actual source-plate units."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json

import numpy as np


def rmse(a, b):
    return np.sqrt(np.mean((a-b)**2,axis=-1))


def main():
    groups=json.loads(Path("groups.json").read_text())
    times=json.loads(Path("timing.json").read_text())
    result={}; records=defaultdict(list); counts={}
    methods=["rna","latent","reference","absolute","contrasts","shuffled","random","naive","dense"]
    for tag,group in groups.items():
        a=np.load(tag+".npz")
        full,truth=a["dense"].astype(float),a["truth"].astype(float)
        arms,dose=a["condition"],a["dose"]
        pairs=[(i,j) for i,j in combinations(range(len(arms)),2) if arms[i]!=arms[j] and dose[i]==dose[j]]
        counts[group]={"arms":len(arms),"pairs":len(pairs),"origin_cells":len(a["source_cells"])}
        for budget in (4,8,16):
            for method in methods:
                key="dense" if method=="dense" else f"{method}_{budget}"
                p=a[key].astype(float)
                stats={"arm_fidelity":rmse(p,full).mean(),"arm_measured":rmse(p,truth).mean()}
                if pairs:
                    left,right=np.array(pairs).T
                    delta=p[left]-p[right]
                    for suffix,target in [("fidelity",full),("measured",truth)]:
                        stats["branch_"+suffix]=rmse(delta,target[left]-target[right]).mean()
                records[(budget,method,group)].append(stats)
    rng=np.random.default_rng(9841)
    bygroup={}
    for budget in (4,8,16):
        summary={}
        for method in methods:
            bygroup[budget,method]={g:{k:float(np.mean([s[k] for s in runs])) for k in runs[0]} for (b,m,g),runs in records.items() if (b,m)==(budget,method)}
            items=list(bygroup[budget,method].values())
            summary[method]={k:float(np.mean([v[k] for v in items if k in v])) for k in set.union(*(set(v) for v in items))}
        result[budget]=summary
    comparisons={}
    for method in methods:
        comparisons[method]={}
        for key in ("branch_fidelity","branch_measured","arm_measured"):
            group=sorted(g for g,v in bygroup[8,method].items() if key in v)
            dif=np.array([bygroup[8,"contrasts"][g][key]-bygroup[8,method][g][key] for g in group])
            ci=np.quantile(dif[rng.integers(len(dif),size=(10000,len(dif)))].mean(1),[.025,.975])
            comparisons[method][key]=dict(difference=float(dif.mean()),wins=int((dif<0).sum()),groups=len(group),conditional_95=ci.tolist())
    cost={}
    for method in ["contrasts","latent","random"]:
        m=[v for v in times if v["budget"]==8 and v["kind"]==method]
        cost[method]={k:float(sum(v[k] for v in m)) for k in ("pilot","compress","query","full")}
    out=dict(scores=result,paired_vs_contrasts=comparisons,units=counts,seconds=cost,
             per_origin={g:{m:v["branch_fidelity"] for (b,m),mp in bygroup.items() if b==8 for gg,v in mp.items() if gg==g and "branch_fidelity" in v} for g in counts})
    Path("support_scores.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(result[8]), json.dumps(cost["contrasts"]), flush=True)


if __name__=="__main__":
    main()
