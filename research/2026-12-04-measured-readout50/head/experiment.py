"""Develop on two historical cohorts, then evaluate frozen configurations on held sources."""
import argparse
import hashlib
import json
import os
import pickle
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from readout import Fit, Panel, catalog, splits, stage_reference, by_origin, detail, tie_mask, regret

HOME=Path(__file__).resolve().parent
BASE=Path("/root/autodl-tmp")
AMP=BASE/"lcw_stage2_amplitude50_20261204"
DIR=BASE/"lcw_stage2_direction100_20261204"


def dump(name,value):
    (HOME/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


@contextmanager
def working(path):
    old=Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old)


def history():
    sys.path.insert(0,str(AMP))
    from data import ewing,historical
    with working(AMP):
        b,tr,_,_=historical()
        e,_=ewing()
    return [Panel("Busch",b.ids[tr],b.prefix[tr],b.start[tr],b.middle[tr],b.y[tr],b.rep[tr],b.acts),
            Panel("A673",e.ids,e.prefix,e.start,e.middle,e.y,e.all_doses[:,3],e.acts)]


def external():
    sys.path.insert(0,str(DIR))
    from panels import chla,os_panel,dalin
    with working(DIR):
        e=chla()
        ix=np.flatnonzero(e.paired)
        for k in ("low","high","all"):
            rep=e.reps[k][ix]
            yield Panel("CHLA9_"+k,e.ids[ix],e.stage[ix],e.start[ix],e.mid[ix],rep.mean(2),rep,e.acts[k])
        for name,reader in (("MG633",os_panel),("Dalin",dalin)):
            data=reader()
            rows,actions=data[:2]
            if rows:
                ids,stages,start,mid,y=map(np.array,zip(*rows))
                yield Panel(name,ids,stages,start,mid,y,None,actions)


def foldpack(d):
    fs=[(Fit(d,tr),i,j) for tr,i,j in splits(d)]
    idx=np.concatenate([i for _,i,_ in fs])
    return fs,idx,d.ids[idx],d.stage[idx]


def predict(folds,d,spec,lane,variant="own"):
    results=[]
    for f,i,j in folds:
        mid=d.mid[i]
        if variant=="swap":
            mid=d.start[i]+(d.mid[j]-d.start[j])
        elif variant=="whole":
            mid=d.mid[j]
        elif variant=="skip":
            delta=d.mid[f.tr]-d.start[f.tr]
            mid=d.start[i]+stage_reference(delta,d.stage[i],d.stage[f.tr])
        results.append(f.predict(d.start[i],mid,d.stage[i],spec,lane))
    return np.concatenate(results)


def develop():
    cohorts=history()
    packs=[foldpack(d) for d in cohorts]
    (HOME/"predictions").mkdir(exist_ok=True)
    lock={}
    logs={}
    for lane in ("readout","origin","same_observed"):
        seen=set()
        traces=[]
        save={}
        common=[np.concatenate([stage_reference(f.y,d.stage[i],f.stages) for f,i,_ in pk[0]])
                for d,pk in zip(cohorts,packs)]
        def metric(arrays):
            scores=[]
            for d,(fs,ix,ids,stages),pred in zip(cohorts,packs,arrays):
                group_scale=np.concatenate([np.repeat(f.scale,len(i)) for f,i,_ in fs])
                v=detail(d.y[ix],pred)
                scores.append(by_origin((v["regret"]+.025*v["pair_rmse"])/group_scale,ids,stages).mean())
            return float(np.mean(scores))
        old=common
        best=metric(old)
        chosen=None
        for spec in catalog():
            proposed=[predict(pk[0],d,spec,lane) for d,pk in zip(cohorts,packs)]
            identity=hashlib.sha256(b"".join(np.round(x,10).tobytes() for x in proposed)).hexdigest()
            diff=max(float(np.max(abs(x-y))) for x,y in zip(proposed,old))
            if identity in seen or diff<1e-8:
                continue
            seen.add(identity)
            trial=metric(proposed)
            keep=trial<best-1e-10
            n=len(traces)+1
            counter=0
            for d,p,last in zip(cohorts,proposed,old):
                counter+=int(np.any(tie_mask(p)!=tie_mask(last),axis=1).sum())
                save[f"{n}_{d.name}"]=p
            traces.append(dict(round=n,spec=spec,incumbent=best,trial=trial,accept=keep,
                               max_change=diff,changed_choices=counter,prediction_sha256=identity))
            if keep:
                best,old,chosen=trial,proposed,spec
            if len(traces)==50:
                break
        assert len(traces)==50
        for d,(fs,ix,ids,stages),b in zip(cohorts,packs,common):
            save[d.name+"_common"]=b
            save[d.name+"_truth"]=d.y[ix]
            save[d.name+"_ids"]=ids
            save[d.name+"_stage"]=stages
            save[d.name+"_scale"]=np.concatenate([np.repeat(f.scale,len(i)) for f,i,_ in fs])
        np.savez_compressed(HOME/"predictions"/("dev_"+lane+".npz"),**save)
        logs[lane]=traces
        lock[lane]=chosen
    dump("rounds.json",logs)
    source=BASE/"lcw_midstate150_20261203/selected/paired-natural.pt"
    dump("lock.json",dict(selected=lock,protocol=digest(HOME/"PROTOCOL.md"),readout=digest(HOME/"readout.py"),
                          experiment=digest(__file__),rounds=digest(HOME/"rounds.json"),first_weights=digest(source)))


def summary(d,pred,ix,ids,stages):
    y=d.y[ix]
    per={k:{m:by_origin(z,ids,stages) for m,z in detail(y,v).items()} for k,v in pred.items()}
    means={k:{m:float(z.mean()) for m,z in vv.items()} for k,vv in per.items()}
    refs=["shared","origin","swap","same_observed","old_direct","old_direct_full"]
    compared={}
    for ref in refs:
        if ref not in per:
            continue
        e=per["own"]["regret"]-per[ref]["regret"]
        leaveone=[np.delete(e,j).mean() for j in range(len(e))]
        draws=np.random.default_rng(439).choice(e,(5000,len(e)),replace=True).mean(1)
        compared[ref]=dict(delta=float(e.mean()),improved=int((e< -1e-10).sum()),
                           by_origin=e.tolist(),max_leaveone=float(max(leaveone)),
                           descriptive_bootstrap95=np.quantile(draws,[.025,.975]).tolist())
    stable_pairs=[]
    n_pairs=n_stable=0
    repeated={}
    if d.rep is not None:
        selected=np.unique(ix)
        winners=np.argmax(d.rep,axis=1)
        unique=np.isclose(d.rep,d.rep.max(1,keepdims=True),atol=1e-10,rtol=0).sum(1)==1
        stable=(winners==winners[:,[0]]).all(1)&unique.all(1)
        n_stable=int(stable[selected].sum())
        from itertools import combinations
        for i,j in combinations(selected,2):
            if d.stage[i]!=d.stage[j] or d.ids[i]==d.ids[j]:
                continue
            n_pairs+=1
            if stable[i] and stable[j] and winners[i,0]!=winners[j,0]:
                stable_pairs.append([str(d.stage[i]),str(d.ids[i]),str(d.actions[winners[i,0]]),
                                     str(d.ids[j]),str(d.actions[winners[j,0]])])
        for k,v in pred.items():
            repeated[k]=[float(by_origin(regret(d.rep[ix,:,rr],v),ids,stages).mean()) for rr in range(d.rep.shape[2])]
    return dict(metrics=means,differences=compared,origin_labels=np.unique(ids).tolist(),scored_menus=len(np.unique(ix)),
                held_fold_rows=len(ix),stable_menus=n_stable,eligible_pairs=n_pairs,stable_distinct_pairs=stable_pairs,
                replicate_regret=repeated, own_swap_choice_changes=int(np.any(tie_mask(pred["own"])!=tie_mask(pred["swap"]),axis=1).sum()),
                gate=bool(stable_pairs and all(v["max_leaveone"] < -1e-10 for v in compared.values())))


def evaluate(d,lock,with_old=False):
    fs,ix,ids,stages=foldpack(d)
    shared=np.concatenate([stage_reference(f.y,d.stage[i],f.stages) for f,i,_ in fs])
    preds={"shared":shared}
    for lane,tag in (("origin","origin"),("same_observed","same_observed"),("readout","own")):
        spec=lock["selected"][lane]
        preds[tag]=shared if spec is None else predict(fs,d,spec,lane)
    for variant in ("swap","whole","skip"):
        spec=lock["selected"]["readout"]
        preds[variant]=shared if spec is None else predict(fs,d,spec,"readout",variant)
    if with_old:
        sys.path.insert(0,str(DIR))
        import direction
        pars=direction.pack(list(zip(d.ids,d.stage,d.start,d.mid,d.y)),d.actions,d.name)
        olds=direction.design(pars)
        np.testing.assert_array_equal(np.concatenate([old.i for old in olds]),ix)
        for key,v in (("old_direct","direct"),("old_direct_full","direct2")):
            preds[key]=np.concatenate([getattr(old,v) for old in olds])
    indexes=dict(ix=ix,swapped=np.concatenate([j for _,_,j in fs]),ids=ids,stages=stages,y=d.y[ix])
    if d.rep is not None:
        indexes["rep"]=d.rep[ix]
    np.savez_compressed(HOME/"predictions"/(d.name+".npz"),**preds,**indexes)
    with (HOME/"predictions"/(d.name+"_weights.pkl")).open("wb") as out:
        pickle.dump([f for f,_,_ in fs],out)
    out=summary(d,preds,ix,ids,stages)
    out["folds"]=len(fs)
    return out


def confirm():
    lock=json.loads((HOME/"lock.json").read_text())
    for key,name in (("readout","readout.py"),("rounds","rounds.json"),("protocol","PROTOCOL.md"),("experiment","experiment.py")):
        assert lock[key]==digest(HOME/name)
    res={}
    for d in external():
        res[d.name]=evaluate(d,lock,with_old=True)
        print(d.name,res[d.name]["metrics"]["own"],flush=True)
    dump("confirmation.json",res)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("develop","confirm"))
    a=p.parse_args()
    develop() if a.mode=="develop" else confirm()
