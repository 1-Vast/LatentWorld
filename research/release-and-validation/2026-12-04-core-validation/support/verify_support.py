"""Recalculate sparse population errors from the archived full output arrays."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np

from experiment import DRUG, load_experiment


def error(matrix):
    return np.linalg.norm(matrix,axis=-1).mean()/np.sqrt(matrix.shape[-1])


def main():
    summary={}
    old=json.loads(Path("continued.json").read_text())
    idx={g:k for k,g in json.loads(Path("groups.json").read_text()).items() if k.startswith("19-")}
    comparisons=0
    worst=0.
    with np.load("continued-predictions.npz") as z:
        for rec in old["all_records"]:
            tag=idx[rec["group"]].replace("19-",str(rec["seed"])+"-")
            key="-"+str(rec["stage"])
            dense=z[tag+"-dense"+key].astype(float)
            target=z[tag+"-truth"+key].astype(float)
            p=z[tag+"-"+rec["mode"]+key].astype(float)
            with np.load(tag+".npz") as a:
                ix=np.asarray([(i,j) for i,j in combinations(range(len(p)),2)
                               if a["condition"][i]!=a["condition"][j] and a["dose"][i]==a["dose"][j]])
            i,j=ix.T
            val=[(error(p-dense),rec["arm_fidelity"]),(error((p-dense)[i]-(p-dense)[j]),rec["fidelity"])]
            if rec["measured"] is not None:
                mask=np.isfinite(target[i,0])&np.isfinite(target[j,0])
                e=p-target
                val.append((error(e[i][mask]-e[j][mask]),rec["measured"]))
            worst=max(worst,max(abs(a-b) for a,b in val))
            comparisons+=len(val)
    assert worst<1e-6
    summary["sciplex"]={"checked":comparisons,"max_abs":worst,"scores":old["scores"]}
    ext=json.loads(Path("mixseq.json").read_text());records=ext["metrics"]
    scales={s:load_experiment(DRUG/f"a-{s}-inherit.pt","cpu")[2].std for s in (19,43)}
    worst=0;comparisons=0
    with np.load("mixseq-predictions.npz") as z:
        for v in records:
            tag=f"{v['seed']}-{v['group']}-{v['order']}-"
            e=(z[tag+v["mode"]].astype(float)-z[tag+"dense"])*scales[v["seed"]]
            i,j=np.triu_indices(len(e),1)
            worst=max(worst,abs(error(e)-v["arm"]),abs(error(e[i]-e[j])-v["branch"]))
            comparisons+=2
    assert worst<1e-6
    groups=sorted(ext["groups"]); methods=sorted(set(q["mode"] for q in records))
    scores={}; wins={}
    for order in (1,2):
        scores[order]={};wins[order]={}
        for m in methods:
            scores[order][m]={}
            for metric in ("arm","branch"):
                bygroup={k:np.mean([v[metric] for v in records if (v["group"],v["mode"],v["order"])==(k,m,order)]) for k in groups}
                scores[order][m][metric]=float(np.mean(list(bygroup.values())))
                if metric=="arm":
                    same=[np.mean([v[metric] for v in records if (v["group"],v["mode"],v["order"])==(k,"centered_three",order)]) for k in groups]
                    wins[order][m]=int(np.sum(np.array(same)<np.array(list(bygroup.values()))))
    cost={}
    for n in (12,64,240):
        records0=[r for r in ext["timing"] if r["n"]==n]
        u=sorted(set(r["group"] for r in records0))
        cost[n]={route:[np.median([r[route] for r in records0 if r["group"]==g]) for g in u] for route in ["dense","sparse"]}
    summary["mixseq"]={"checked":comparisons,"max_abs":worst,"n_cells":ext["groups"],"scores":scores,"centered_arm_wins":wins,"seconds":cost}
    Path("verification-support.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary["mixseq"],ensure_ascii=False))


if __name__=="__main__":
    main()

