"""Independent Excel parser, score definitions and full refit comparison."""
from collections import defaultdict,Counter
import itertools,json,hashlib,statistics,sys
from pathlib import Path
import numpy as np
import openpyxl

def main(root):
    out=root/"results"; fresh=root/"fresh"
    meta=json.loads((out/"splits.json").read_text())
    table=openpyxl.load_workbook(root/"raw/dtp2.xlsx",read_only=True,data_only=True).active.values
    next(table); next(table)
    chosen={tuple(act):i for i,act in enumerate(meta["actions"])}
    groups=defaultdict(lambda:defaultdict(list))
    for line,compound,dose,_,design,ref,area,veh,*_ in table:
        if str(design).lower()!="sequential" or line not in meta["lines"] or (compound,dose) not in chosen:continue
        if not all(isinstance(v,(int,float)) for v in (ref,area,veh)) or ref<=0:continue
        groups[meta["lines"].index(line),ref,veh][chosen[compound,dose]].append((ref-area)/ref)
    ordered=list(sorted(groups))
    p=np.load(out/"predictions.npz")
    reports=json.loads((out/"scores_full.json").read_text())
    error=[]; matched=0
    choices=defaultdict(lambda:Counter())
    for r in reports:
        line=meta["lines"].index(r["line"])
        if r["group"]=="pooled":continue
        g=ordered[int(r["group"])]
        assert g[0]==line
        actions=sorted(groups[g])
        u=[statistics.median(groups[g][a]) for a in actions]
        tag=f"{r['panel']}_{r['fold']}_g{line}_{r['group']}"
        assert actions==p[tag+"_actions"].tolist()
        error.extend(abs(np.array(u)-p[tag+"_utility"]))
        for model,given in r["scores"].items():
            pred=p[tag+"_"+model].tolist()
            selected=[j for j,s in enumerate(pred) if max(pred)-s<=1e-9]
            best=[j for j,s in enumerate(u) if max(u)-s<=1e-10]
            hit=len(set(selected)&set(best))/len(selected)
            regret=max(u)-statistics.mean(u[j] for j in selected)
            square=[];good=[]
            for a,b in itertools.combinations(range(len(actions)),2):
                observed=u[a]-u[b]; forecast=pred[a]-pred[b]
                square.append((observed-forecast)**2)
                if abs(observed)>1e-10:
                    good.append(.5 if abs(forecast)<=1e-9 else float(observed*forecast>0))
            for value,key in ((hit,"hit"),(regret,"regret"),(statistics.mean(square)**.5,"rmse"),
                              (statistics.mean(good) if good else .5,"pair")):
                error.append(abs(value-given[key]))
            matched+=1
        if r["panel"]=="primary":
            for model in ("zero","common","direct","swapped"):
                a=r["scores"]["open"]["hit"];b=r["scores"][model]["hit"]
                choices[model]["better" if a>b+1e-9 else "worse" if b>a+1e-9 else "equal"]+=1
    diffs={}
    for n in ("summary.json","scores_full.json","splits.json"):
        diffs[n]=json.loads((out/n).read_text())==json.loads((fresh/n).read_text())
    q=np.load(fresh/"predictions.npz")
    assert set(q.files)==set(p.files)
    maximum=max(float(np.nanmax(abs(q[k]-p[k]))) for k in p if np.any(np.isfinite(p[k])))
    assert max(error)<1e-10 and maximum<1e-8 and all(diffs.values()),(max(error),maximum,diffs)
    data=dict(matched_score_sets=matched,max_excel_metric_discrepancy=float(max(error)),
              fresh_fit_metrics_identical=diffs,fresh_fit_array_keys=len(p.files),fresh_fit_prediction_max_abs=maximum,
              raw_decision_counts=choices,
              data_sha={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((root/"raw").glob("*_LUNG.tsv.gz"))})
    (out/"source_audit.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)
if __name__=="__main__":main(Path(sys.argv[1]))
