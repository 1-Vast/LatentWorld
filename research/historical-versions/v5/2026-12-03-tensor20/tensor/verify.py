"""Rebuild held targets and nested decisions from archived counts, independently of fitting."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify(args):
    base=args.out
    dev=read_json(base/"development.json")
    scores=read_json(base/"scores.json")
    pred=np.load(base/"predictions.npz")
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    assert scores["lock"]==sha(base/"development.json")
    for path in (args.counts,args.annotation):
        assert dev["lock"][path.name]==sha(path)
    with gzip.open(args.annotation,"rt") as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r["barcode_number"]))
    keys=("TgfB","BMP","Wnt","RA","Fgf","Shh")
    first=[tuple(int(r["step2_"+k]) for k in keys) for r in rows]
    second=[tuple(int(r["step3_"+k]) for k in keys) for r in rows]
    levels=sorted(set(first))
    raw=np.load(args.counts)
    ends={i:[] for i in range(len(levels))}
    mids={}
    for ix,(x,a,n) in enumerate(zip(first,second,raw["n"])):
        if n>=10:
            group=levels.index(x)
            if min(a)<0:
                assert group not in mids
                mids[group]=ix
            else:
                ends[group].append(ix)
    linked={g for g in mids if ends[g]}
    branches=sorted(g for g in linked if len(ends[g])>1)
    assert len(linked)==12 and len(branches)==6
    counts=raw["counts"].astype(float)
    y=np.log1p(counts*10000 / np.maximum(counts.sum(1,keepdims=True),1))
    differences=[]; decisions=0; active={k:np.zeros(15,int) for k in ("open","measured","direct")}
    accepted={k:np.zeros(15,int) for k in active}
    for name, fold in dev["folds"].items():
        for route, log in fold.items():
            assert len(log)==15
            for ix,step in enumerate(log):
                old=np.array(step["old"]); new=np.array(step["new"])
                assert step["round"]==ix+1 and len(old)==4 and len(new)==4
                assert bool(new.mean()<old.mean()-1e-10)==step["accept"]
                if ix:
                    assert np.max(abs(old-previous))<1e-9
                active[route][ix]+=(np.max(abs(new-old))>1e-10)
                accepted[route][ix]+=step["accept"]
                previous=new if step["accept"] else old
                decisions+=1
    scores_checked=0
    target_diff=0.
    all_groups={}
    for row in scores["rows"]:
        g,h=row["prefix"],row["partner"]
        train=sorted(linked-{g,h})
        tag=row["key"]
        # Rebuild the train-only gene selector. A group contributes equal total weight.
        center=np.mean([np.mean(y[ends[v]],axis=0) for v in train],axis=0)
        gene=np.argsort(-center,kind="stable")[:64]
        assert np.array_equal(gene,pred[tag+"_genes"])
        pairs=list(itertools.combinations(ends[g],2))
        t=np.stack([y[i,gene]-y[j,gene] for i,j in pairs])
        target_diff=max(target_diff,float(np.abs(t-pred[tag+"_truth"]).max()))
        actions={second[k] for v in train for k in ends[v]}
        seen=np.array([second[i] in actions and second[j] in actions for i,j in pairs])
        assert np.array_equal(seen,pred[tag+"_seen"])
        for method,record in row["scores"].items():
            e=np.mean((t-pred[tag+"_"+method])**2,axis=-1)**.5
            all_groups.setdefault((g,method),[]).append(e.mean())
            for label,subset in (("rmse",e),("seen",e[seen]),("unseen",e[~seen])):
                if len(subset):
                    differences.append(abs(subset.mean()-record[label]))
                    scores_checked+=1
                else:
                    assert record[label] is None
    for method,by_group in scores["prefix"].items():
        values=[np.mean(all_groups[h,method]) for h in branches]
        differences.extend(abs(x-by_group[str(k)]) for k,x in zip(branches,values))
        differences.append(abs(np.mean(values)-scores["mean"][method]))
    assert decisions==675 and target_diff<1e-12 and max(differences)<1e-12
    out=dict(prefixes=len(branches),retained_middle_and_terminal=len(linked),
             terminal_conditions=sum(len(ends[h]) for h in linked),
             unique_contrasts=sum(len(list(itertools.combinations(ends[h],2))) for h in branches),
             decisions_checked=decisions,active={k:a.tolist() for k,a in active.items()},
             accepted={k:a.tolist() for k,a in accepted.items()},scalar_held_scores=scores_checked,
             raw_target_max_abs=target_diff,metric_max_abs=max(differences))
    if args.replay:
        other=np.load(args.replay/"predictions.npz")
        assert other.files==pred.files
        mx=max(float(np.max(abs(other[k].astype(float)-pred[k].astype(float)))) for k in pred.files)
        lock2=read_json(args.replay/"development.json")["folds"]
        same=sum(a["accept"]==b["accept"] for k,v in dev["folds"].items() for r,steps in v.items()
                 for a,b in zip(steps,lock2[k][r]))
        assert mx<1e-8 and same==675
        out["independent_platform"]=dict(array_count=len(pred.files),max_abs=mx,decisions_match=same)
    if (base/"native_scores.json").is_file():
        ns=read_json(base/"native_scores.json"); nd=read_json(base/"native_development.json")
        assert ns["development_sha256"]==sha(base/"native_development.json")
        actual=hashlib.sha256((args.core/"src/world/transition.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        assert actual==nd["normalized_core_sha256"]
        for name in ("native_readout.py","NATIVE-PROTOCOL.md"):
            hashkey="normalized_"+("script" if name.endswith(".py") else "protocol")+"_sha256"
            script=Path(__file__).with_name(name)
            assert hashlib.sha256(script.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==nd[hashkey]
        npred=np.load(base/"native_predictions.npz"); ndiffs=[]
        for fold in nd["splits"].values():
            for r in fold.values():
                assert np.asarray(r["inner"]).shape==(4,15) and int(np.argmin(np.mean(r["inner"],axis=0)))==r["step"]
        for row in ns["rows"]:
            tag=row["key"]; t=pred[tag+"_truth"]
            assert np.array_equal(t,npred[tag+"_truth"])
            for method,values in row["scores"].items():
                actual=np.sqrt(np.mean((npred[tag+"_"+method]-t)**2,axis=-1)).mean(axis=-1)
                ndiffs.extend(abs(actual-np.asarray(values)))
        for m in ns["mean"]:
            grouped=[np.mean([r["scores"][m] for r in ns["rows"] if r["prefix"]==h]) for h in branches]
            ndiffs.extend(abs(x-ns["prefix"][m][str(h)]) for x,h in zip(grouped,branches))
            ndiffs.append(abs(np.mean(grouped)-ns["mean"][m]))
        assert max(ndiffs)<1e-12
        out["native"]=dict(held_seed_scores=600,selected_checkpoints=60,metric_max_abs=max(ndiffs),
                           normalized_core_sha256=nd["normalized_core_sha256"])
        if args.replay and (args.replay/"native_predictions.npz").exists():
            other=np.load(args.replay/"native_predictions.npz")
            local=read_json(args.replay/"native_development.json")["splits"]
            mx=max(float(np.max(abs(npred[k]-other[k]))) for k in npred.files)
            matched=sum(v[m]["step"]==local[k][m]["step"]
                        for k,v in nd["splits"].items() for m in v)
            assert matched==60 and mx<1e-5
            out["native"]["platform_replay"]=dict(array_count=len(npred.files),max_abs=mx,matched=matched)
    (base/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("counts","annotation","out","core"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--replay",type=Path)
    verify(p.parse_args())
