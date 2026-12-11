"""Rebuild pseudobulk truth, replay saved weights, and independently score clone pairs."""
import importlib.util
import itertools
import json
import os
import hashlib

import numpy as np
import torch

from train import ARCHIVE, CONFIG, HERE, MODELS, advance, budget_ids, build_world, prep
from score import clone_interval, interaction_bootstrap


def score_arrays(pred, true):
    diff=pred[:,0]-pred[:,1]-(true[:,0]-true[:,1])
    clone=np.sqrt(np.mean(diff**2,axis=1))
    # Independent of score_curve.metrics: explicitly enumerate unordered pairs.
    pairs=np.zeros((len(diff),len(diff)))
    for i,j in itertools.combinations(range(len(diff)),2):
        x=(pred[i,0]-pred[j,0])-(pred[i,1]-pred[j,1])
        y=(true[i,0]-true[j,0])-(true[i,1]-true[j,1])
        pairs[i,j]=pairs[j,i]=np.sqrt(np.mean((x-y)**2))
    return {"branch":clone,"interaction":pairs.sum(1)/(len(diff)-1),"pair_matrix":pairs}


def audit():
    os.chdir(ARCHIVE)
    data=np.load(ARCHIVE/"cells.npz")
    rebuilt=np.zeros_like(data["target"],dtype=np.float64)
    for i in range(len(rebuilt)):
        for j in range(5):
            cells=data["values"][(data["group"]==i)&(data["stage"]==j)]
            if len(cells):
                rebuilt[i,j]=np.mean(cells,axis=0,dtype=np.float64)
    visible=data["count"]>0
    pseudobulk_max=float(np.max(abs(rebuilt[visible]-data["target"][visible])))
    assert pseudobulk_max<2e-5
    curves={};pair_matrices={}; checkpoint_max=0.; prediction_score_max=0.; replayed=0
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    original_scores=json.loads((HERE/"scores.json").read_text())["metrics"]
    final_path=HERE/"branch_world_final.py"
    if not final_path.is_file():
        final_path=HERE.parent/"method"/"branch_world.py"
    spec=importlib.util.spec_from_file_location("final_branch_world",final_path)
    final=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(final)
    for seed,kind in itertools.product((71,103),("native","lowrank")):
        torch.manual_seed(seed+20261204)
        before=build_world(CONFIG,kind).state_dict()
        torch.manual_seed(seed+20261204)
        after=final.build_world(CONFIG,kind).state_dict()
        assert before.keys()==after.keys() and all(torch.equal(before[k],after[k]) for k in before)
    rows={}
    for f in range(5):
        d,xs,c,s=prep(f)
        test=np.flatnonzero(d["fold"]==f)
        good=np.flatnonzero((d["count"][test,3:5]>0).all(1))
        full=np.flatnonzero((d["count"][test]>0).all(1))
        dst=d["target"][test[good],3:5]
        for b,seed,model in itertools.product((0,4,12),(71,103),MODELS):
            dirs=["artifacts","matched"] if b!=12 and model in ("state","both") else ["artifacts"]
            for directory in dirs:
                path=HERE/directory
                tag=f"{f}-{seed}-{b}-{model}"
                w=final.build_world(CONFIG,MODELS[model][0]).cuda()
                w.load_state_dict(torch.load(path/(tag+".pt"),weights_only=True))
                w.eval()
                with torch.no_grad():
                    *_, m, end=advance(w,xs[0],test,c,s,MODELS[model][2])
                with np.load(path/(tag+".npz")) as a:
                    dev=max(np.max(abs(a["mid"]-m.cpu().numpy())),np.max(abs(a["end"]-end.cpu().numpy())))
                    checkpoint_max=max(checkpoint_max,float(dev))
                    dst64=dst.astype(np.float64)
                    stats=score_arrays(a["end"][good].astype(np.float64),dst64)
                    cstats=score_arrays(a["end"][full].astype(np.float64),d["target"][test[full],3:5].astype(np.float64))
                    rows[directory,f,b,seed,model]={k:v for k,v in stats.items() if k!="pair_matrix"}
                    rows[directory,f,b,seed,model]["complete_branch"]=cstats["branch"]
                    if model in ("state","both"):
                        skip=score_arrays(a["skip_mean"][good].astype(np.float64),dst64)
                        rows[directory,f,b,seed,model]["skip"]=skip["branch"]
                        sub=a["swap"][good][:,good].astype(np.float64)
                        err=(sub[:,:,0]-sub[:,:,1])-(dst64[:,0]-dst64[:,1])[:,None]
                        rm=np.sqrt(np.mean(err**2,axis=2))
                        np.fill_diagonal(rm,np.nan)
                        rows[directory,f,b,seed,model]["swap"]=np.nanmean(rm,axis=1)
                    pair_matrices[directory,f,b,seed,model]=stats["pair_matrix"]
                    replayed+=1
    for b,m in itertools.product((0,4,12),MODELS):
        for key in ("branch","interaction","complete_branch"):
            byfold=[np.mean([rows["artifacts",f,b,s,m][key] for s in (71,103)],axis=0) for f in range(5)]
            diff=float(abs(np.concatenate(byfold).mean()-original_scores[str(b)][m+"/"+key]))
            prediction_score_max=max(prediction_score_max,diff)
        if m not in ("state","both"): continue
        directory="artifacts" if b==12 else "matched"
        curves[f"{b}:{m}"]={}
        for key in ("branch","interaction","complete_branch","skip","swap"):
            byfold=[np.mean([rows[directory,f,b,s,m][key] for s in (71,103)],axis=0) for f in range(5)]
            curves[f"{b}:{m}"][key]=float(np.concatenate(byfold).mean())
    comparisons={}
    for m in ("state","both"):
        for ba,bb in [(4,0),(12,0),(12,4)]:
            a="artifacts" if ba==12 else "matched"
            stats={}
            for key in ("branch","interaction"):
                delta=[np.mean([rows[a,f,ba,s,m][key]-rows["matched",f,bb,s,m][key] for s in (71,103)],axis=0) for f in range(5)]
                ci=clone_interval(np.concatenate(delta))
                if key=="interaction":
                    mats={f:{"diff":np.mean([pair_matrices[a,f,ba,s,m]-pair_matrices["matched",f,bb,s,m] for s in (71,103)],axis=0)} for f in range(5)}
                    ci["ci95"]=interaction_bootstrap(mats,"diff")
                ci["fold_means"]=[float(x.mean()) for x in delta]
                stats[key]=ci
            comparisons[f"{m}:{ba} minus {bb}"]=stats
    poison_max=0.;poison_n=0
    for p in sorted((HERE/"poison").glob("*.npz")):
        with np.load(p) as a, np.load(HERE/"artifacts"/p.name) as c:
            poison_max=max(poison_max,float(np.max(abs(a["end"]-c["end"]))))
            poison_n+=1
    assert replayed==190 and checkpoint_max<5.e-6 and prediction_score_max<5.e-7
    assert poison_n==15 and poison_max==0
    budget_trace={}
    for f in range(5):
        src,mid,all_ids=budget_ids(data,f,12)
        for b in (0,4,12):
            tr,dm,ids=budget_ids(data,f,b)
            assert np.array_equal(src,tr) and np.array_equal(mid,dm) and len(ids)==b and set(ids)<=set(mid)
            assert np.all(data["count"][ids]>0) and not np.any(data["fold"][ids]==f)
        budget_trace[str(f)]=len(all_ids)
    payload=dict(replayed=replayed,raw_pseudobulk_max_abs=pseudobulk_max,
                 final_module_sha256=hashlib.sha256(final_path.read_bytes()).hexdigest(),
                 same_initial_state_dict=4,
                 weight_replay_max_abs=checkpoint_max,independent_score_max_abs=prediction_score_max,
                 poisoned_runs=poison_n,poisoned_prediction_max_abs=poison_max,
                 full_training_trajectories_by_fold=budget_trace,
                 dataset_sha256=hashlib.sha256((ARCHIVE/"cells.npz").read_bytes()).hexdigest(),
                 matched_label_curves=curves,matched_paired=comparisons)
    (HERE/"verification.json").write_text(json.dumps(payload,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in payload.items() if not k.startswith("matched")}))


if __name__=="__main__":
    audit()
