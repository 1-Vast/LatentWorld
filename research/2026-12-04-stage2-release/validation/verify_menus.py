"""Re-score two CHLA-9 experiments from held-out scores with the released evaluator."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import pickle
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def check(code, archive, run):
    sys.path.insert(0,str(code))
    from src.drug.decision_evaluation import evaluate_decisions
    old=archive/"lcw_chla_readout100_20261204"
    sup=archive/"lcw_different100_8mTduj"
    with (archive/"lcw_stage2_direction100_20261204/raw/chla.pkl").open("rb") as f:
        cells=pickle.load(f)
    truth=np.asarray(cells.reps["low"])[cells.paired]
    ids=np.asarray(cells.ids)[cells.paired].astype(str)
    stages=np.asarray(cells.stage)[cells.paired].astype(str)
    actions=cells.acts["low"]
    sources=read(old/"out/CHLA9_design.json")
    predictions=np.load(old/"out/CHLA9.npz")
    reference=read(old/"CHLA9_results.json")
    errors=[]
    def agree(a,b):
        errors.append(abs(float(a)-float(b)))
        assert np.isclose(a,b,rtol=0,atol=1e-8),(a,b)
    def record(unit, stage, actions, val, predicted=None):
        row=dict(unit=str(unit),case=str(stage),actions=list(actions),common_context=str(stage),
                 protocol=str(stage),input_id=str(unit),observed=val.mean(1).tolist())
        if predicted is not None:
            row.update(repeats=val.T.tolist(),predictions={k:v.tolist() for k,v in predicted.items()})
        return row
    def score(train,test, comparisons):
        spec=dict(direction="maximize",unit_label="lineage",outcome_unit="functional utility",
                  train=train,test=test,reversal_pairs=comparisons,severe_regret_threshold=.25)
        return spec,evaluate_decisions(spec)
    def counters(ledger, result):
        for method,data in result["reversal_pairs"]["methods"].items():
            for k,v in data.items():
                ledger[method][k]+=v
    def greedy_risk(loss, weight):
        # A weighted quantile integral, calculated separately from the core histogram.
        loss=np.asarray(loss); weight=np.asarray(weight)/sum(weight)
        order=np.argsort(-loss)
        high=np.cumsum(weight[order]); low=np.r_[0.,high[:-1]]
        return dict(mean_regret=float(weight@loss),max_regret=float(max(loss)),
                    severe_rate=float(weight@(loss>.25)),
                    worst_20pct_mean_regret=float((np.minimum(high,.2)-np.minimum(low,.2))@loss[order]/.2))
    def independent_fold_risk(panel, report):
        # Reconstruct unit/menu and top-tie masses from the input, without using score records.
        from collections import Counter
        units=Counter(r["unit"] for r in panel["test"])
        for name in panel["test"][0]["predictions"]:
            loss,wei=[],[]
            for row in panel["test"]:
                y=np.array(row["observed"]);x=np.array(row["predictions"][name])
                winners=y[x.max()-x<=1e-9]
                loss.extend(y.max()-winners)
                wei.extend([1/(len(units)*units[row["unit"]]*len(winners))]*len(winners))
            for k,x in greedy_risk(loss,wei).items():
                agree(x,report["decision_risk"]["methods"][name][k])
    names=["own","swapped","direct_full","measured_direct","common","old","old_swap"]
    tally=defaultdict(lambda: defaultdict(int)); costs=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for fold, info in enumerate(sources):
        selected=np.flatnonzero(predictions["fold"]==fold)
        train=[record(ids[i],stages[i],actions,truth[i]) for i in info["train"]]
        test=[]; pairs=[]
        for k in selected:
            i,j=int(predictions["i"][k]),int(predictions["j"][k])
            np.testing.assert_allclose(truth[i].mean(1),predictions["y"][k],rtol=0,atol=1e-10)
            test.append(record(ids[i],stages[i],actions,truth[i],{n:predictions[n][k] for n in names}))
            if i<j:pairs.append([[ids[i],stages[i]],[ids[j],stages[j]]])
        panel,result=score(train,test,pairs)
        independent_fold_risk(panel,result)
        if fold==0:
            query=run/"example-held-fold.json";out=run/"example-release-result.json"
            query.write_text(json.dumps(panel))
            with (run/"decision-cli.log").open("w") as log:
                subprocess.run([sys.executable,str(code/"main.py"),"evaluate-decisions",
                                "--data",str(query),"--out",str(out)],check=True,stdout=log,stderr=subprocess.STDOUT)
            assert read(out)["reversal_pairs"]==json.loads(json.dumps(result["reversal_pairs"]))
        counters(tally,result)
        for row in result["records"]:
            for n in names:
                costs[n][row["unit"]][row["case"]].append(row["scores"][n]["menu_regret"])
    plain={}
    for n in names:
        cost=float(np.mean([np.mean([np.mean(vals) for vals in v.values()]) for v in costs[n].values()]))
        agree(cost,reference["scores"][n])
        for oldkey,newkey in [("strict","strict_reversals"),("DID","contrast_direction_correct"),("full","both_menu_winners")]:
            agree(tally[n][newkey],reference["flip"][n][oldkey])
        plain[n]=dict(mean_regret=cost,**dict(tally[n]))
    # Each supplemental fold has its own training set, an auxiliary culture and two held cultures.
    ms=read(sup/"measured.json");ps=read(sup/"predicted.json")
    meta=read(sup/"metadata.json");assays=np.load(sup/"stages.npz")
    archive_score=read(sup/"scores.json"); flip=read(sup/"decisions.json")["counts"]
    methods=["model","model_predicted","model_skip","model_swap_predicted","supplemented","shared_cov","kernel"]
    supplementary={}
    for menu in ("low","all"):
        stages_checked=["ec2_"+menu,"vdc3_"+menu]
        ledger=defaultdict(lambda:defaultdict(int)); by_stage=defaultdict(lambda:defaultdict(list))
        for stage in stages_checked:
            ids2=meta[stage]["ids"];acts=meta[stage]["acts"];vals=assays[stage+"_assays"]
            for m,p in zip(ms[stage],ps[stage]):
                assert (m["ids"],m["train"],m["bank"])==(p["ids"],p["train"],p["bank"])
                assert not set([m["bank"],*m["train"]]) & set(m["ids"])
                train=[record(u,stage,acts,vals[ids2.index(u)]) for u in m["train"]]
                test=[]
                for h,u in enumerate(m["ids"]):
                    v=vals[ids2.index(u)]
                    np.testing.assert_allclose(v,m["rep"][h],atol=1e-11,rtol=0)
                    models={**m["policy"],**p["policy"]}
                    r=record(u,stage,acts,v,{n:np.array(models[n][h]) for n in methods})
                    r["observed"]=v[:,-1].tolist()  # third technical readout was this protocol's scoring target
                    test.append(r)
                panel,res=score(train,test,[[[m["ids"][0],stage],[m["ids"][1],stage]]])
                independent_fold_risk(panel,res)
                counters(ledger,res)
                for r in res["records"]:
                    for n in methods:by_stage[n][stage].append(r["scores"][n]["menu_regret"])
        block={}
        for n in methods:
            a,b=[by_stage[n][s] for s in stages_checked]
            raw=greedy_risk(a+b,[.5/len(a)]*len(a)+[.5/len(b)]*len(b))
            ref=archive_score["primary_"+menu+"_r3"][n]
            for k,oldkey in [("mean_regret","mean"),("worst_20pct_mean_regret","cvar20"),("max_regret","max"),("severe_rate","severe_regret")]:
                agree(raw[k],ref[oldkey])
            if menu=="low":
                for k,oldkey in [("strict_reversals","both"),("both_menu_winners","both_top"),("contrast_direction_correct","interaction")]:
                    agree(ledger[n][k],flip[n][oldkey])
            block[n]=dict(**raw,**ledger[n])
        supplementary[menu]=block
    (run/"decisions.json").write_text(json.dumps({"without_auxiliary":plain,
        "auxiliary_other_culture":supplementary,"numerical_comparisons":len(errors),
        "maximum_absolute_difference":max(errors)},indent=2)+"\n")


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("--code",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--archives",type=Path,default="/root/autodl-tmp");a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    check(a.code.resolve(),a.archives.resolve(),a.out.resolve())
