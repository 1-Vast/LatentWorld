"""Independent endpoint scoring and held-out-label intervention for the local edits."""
from pathlib import Path
import json
import numpy as np
import molecular as m
import directed


def run():
    d,U,gate,_=m.programs()
    splits=m.previous.folds(d[5])
    read=lambda n:json.loads(Path(n).read_text())
    z=np.load("molecular-predictions.npz")
    z2=np.load("directed-predictions.npz")
    reported=read("molecular.json")
    directional=read("directed.json")
    errors=[]
    leak=[]
    paths=0
    legal=0
    gates=m.cases(gate)
    for f,(t,v) in enumerate(splits):
        drug=d[5][v]
        y=d[4][v]
        assert not set(drug).intersection(d[5][t]) and np.array_equal(y,z[f"{f}/truth"])
        assert np.array_equal(drug,z[f"{f}/drug"])
        paths+=len(v)
        mask=np.isfinite(z[f"{f}/swap"]).all(1)
        legal+=sum(mask)
        for archive,rep in ((z,reported),(z2,directional)):
            for method,units in rep["per_drug"].items():
                pred=archive[f"{f}/{method}"]
                residual=np.linalg.norm(y-pred,axis=1)/np.sqrt(y.shape[1])
                for group in set(drug):
                    val=residual[drug==group].mean()
                    if np.isfinite(val):
                        errors.append(abs(val-units[group]))
        changed=list(d)
        for pos in (3,4):
            changed[pos]=d[pos].copy()
            changed[pos][v]=1234.
        for mod,rep,archive in ((m,reported,z),(directed,directional,z2)):
            fn=m.predictions if mod==m else directed.predict
            pred=dict(fn(changed,U,{"aligned":gate},t,v,*rep["configs"][f]["aligned"]))["aligned"]
            leak.append(float(np.max(np.abs(pred-archive[f"{f}/aligned"]))))
    additional=[]
    for method,val in reported["matched"].items():
        per=[]
        for f,(_,v) in enumerate(splits):
            ok=np.isfinite(z[f"{f}/swap"]).all(1)
            drug=d[5][v][ok]
            y=(d[4][v]-z[f"{f}/{method}"])[ok]
            rmse=np.linalg.norm(y,axis=1)/np.sqrt(y.shape[1])
            per.extend(rmse[drug==g].mean() for g in set(drug))
        additional.append(abs(float(np.mean(per))-val))
    order=read("order.json")
    archive=np.load("order-predictions.npz")
    schedule_diff=[]
    decisions=0
    for system,panel in order.items():
        observed=archive[system+".truth"].sum(axis=-1)
        outcome=np.log(observed[-1]/observed[0])
        banned=set(panel["excluded"])
        pairs=[(i,i+3) for i in (8,9,10,20,21,22) if not {i,i+3}&banned]
        for k,row in panel["methods"].items():
            pred=np.log(archive[system+"."+k].sum(-1))
            diffs,costs,hits=[],[],[]
            for i,j in pairs:
                for c in range(pred.shape[1]):
                    dv=pred[i,c]-pred[j,c]
                    dy=outcome[i,c]-outcome[j,c]
                    if not np.isfinite(dv+dy):
                        continue
                    diffs.append((dv-dy)**2)
                    # The smaller growth is preferable. Split ties equally.
                    a=.5 if abs(dv)<=1e-10 else float(dv<0)
                    costs.append(a*max(dy,0)+(1-a)*max(-dy,0))
                    hits.append(1. if abs(dy)<1e-10 else (a if dy<0 else 1-a))
            decisions+=len(hits)
            schedule_diff.extend(abs(a-b) for a,b in [(np.sqrt(np.mean(diffs)),row["order_rmse"]),
                  (np.mean(costs),row["order"]["regret"]),(sum(hits),row["order"]["hits"])])
    out=dict(paths=paths,matched_paths=int(legal),drug_unit_scores=len(errors),matched_scores=len(additional),
             largest_RNA_score_difference=max(errors+additional),
             held_out_replacements=len(leak),largest_open_prediction_change=max(leak),
             order_decisions_across_methods=decisions,largest_order_summary_difference=max(schedule_diff))
    assert max(errors+additional+schedule_diff+leak)<1e-7
    Path("verification.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    run()
