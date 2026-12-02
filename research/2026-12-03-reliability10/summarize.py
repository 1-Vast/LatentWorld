"""Aggregate held-group errors and explicit subgroups after all selections are frozen."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

META = {"x0","middle","y","stage","ids","groups","mid_count","p","genes"}

def evaluate(data, select):
    g = data["groups"][select]
    groups = sorted(set(g))
    e = {}
    for method in set(data)-META:
        pred = data[method][select]
        err = np.sqrt(np.mean((pred-data["y"][select])**2, axis=1))
        e[method] = {str(i):float(np.mean(err[g == i])) for i in groups}
    p = data["p"][select]
    day = data["stage"][select]
    comparisons = {}
    for baseline in ["same_direct","ridge","direct","plain","shuffled","prev_open"]:
        delta = np.array([e["open"][i]-e[baseline][i] for i in groups])
        sample = np.random.default_rng(666).choice(delta,(10000,len(groups))).mean(1)
        comparisons[baseline] = dict(mean=float(delta.mean()), wins=int((delta < 0).sum()),
            group_bootstrap95=np.quantile(sample,[.025,.975]).tolist() if len(groups)>1 else None)
    return dict(histories=len(set(data["ids"][select])),windows=len(g),groups=groups,
        rmse={k:float(np.mean(list(v.values()))) for k,v in sorted(e.items())},
        by_group={k:e[k] for k in ["open","same_direct","ridge","plain","shuffled","restart","prev_open"]},
        paired=comparisons,
        start_clock=dict(stage_accuracy=float(np.mean(p.argmax(1)==day)),
            expected_time_mae_hours=float(np.mean(np.abs(p@np.arange(p.shape[1])-day))*24),
            candidate_stages=p.shape[1]))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("coverage",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    with args.coverage.open(encoding="utf-8-sig") as file:
        cov={row["trajectory"]:row for row in csv.DictReader(file,delimiter="\t")}
    scores={}; development={}
    for run in ("runs","runs-hash"):
        for study in sorted((args.root/run).iterdir()):
            if not study.is_dir():continue
            records=[]; folds={}
            for fold in sorted(study.iterdir()):
                with np.load(fold/"results.npz",allow_pickle=False) as a:
                    records.append({k:a[k] for k in a.files if k!="genes"})
                lock=json.loads((fold/"freeze.json").read_text())
                folds[fold.name] = {route:[
                    dict(round=row["round"], change=row["field"],before=row["before"],candidate=row["candidate"],
                         accepted=row["accepted"],different=row["change"]>1e-12) for row in trace]
                    for route,trace in lock["dev_trace"].items()}
            data={k:np.concatenate([d[k] for d in records]) for k in records[0]}
            key=f"{run}/{study.name}"
            development[key]=folds
            ix={"all":np.ones(len(data["y"]),dtype=bool)}
            if study.name=="cuomo":
                ix.update(midpoint_repeated=data["mid_count"]>=2,midpoint_single=data["mid_count"]==1,
                    donor_unused_in_prior_fit=np.array([cov[i]["prior_donor_used"]=="False" for i in data["ids"]]),
                    donor_absent_from_prior_cultures=np.array([cov[i]["donor_in_prior_culture"]=="False" for i in data["ids"]]),
                    expt37=data["groups"]=="expt_37",origin_D0=data["stage"]==0,origin_D1=data["stage"]==1)
            scores[key]={k:evaluate(data,v) for k,v in ix.items() if np.any(v)}
    args.out.mkdir(parents=True,exist_ok=True)
    for name,obj in [("summary",scores),("development",development)]:
        (args.out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
