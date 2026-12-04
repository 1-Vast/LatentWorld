"""Cross-study test of the predeclared early-RNA conditional joint fate module."""
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

LIB = Path("/root/autodl-tmp/lcw_clone_concordance.H7I4lZ9r")
sys.path.insert(0, str(LIB))
import forecast as fc
import reprogram
import triples


def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def score(base, day):
    d = np.load(base/f"day{day}-day28-D0.npz")
    x, y, fold = d["x"], d["y"], d["fold"]
    ids = np.array(["BiddyD0_"+str(i) for i in d["ids"]])
    lab = d["fate_names"]
    out = base/f"d{day}-testing"
    out.mkdir(exist_ok=True)
    os.chdir(out)
    fc.ROOT=out
    scores, full, threes = {}, {}, {}
    fold_names = []
    for t in range(5):
        name = f"Biddy-D{day}-fold{t}"
        keep = fold != t
        high = np.argsort(-x[keep].mean(0), kind="stable")[:1024]
        genes = high[np.argsort(-x[keep][:, high].var(0), kind="stable")[:128]]
        np.savez_compressed(name+".npz", x=x[:,genes], y=y/y.sum(1, keepdims=True), future_n=y.sum(1),
                            group=ids, split=np.where(keep,"train","test"), classes=lab,
                            source_n=d["n_early"], genes=d["genes"][genes])
        fold_names.append(name)
        scores[name] = fc.evaluate(name)
        save("scores.json", scores)
        full[name] = reprogram.mixture_competitor(name)
        threes[name] = triples.evaluate(name)
        save("mixture-scores.json", full)
        save("triple-scores.json", threes)
    per = {"pairs": {}, "triples": {}}
    all_ids = {"pairs": [], "triples": []}
    def add(which, key, vals):
        per[which].setdefault(key, []).extend(vals.tolist())
    for name in fold_names:
        x, p2, split, profiles, _ = fc.load(name)
        ytr=p2[split=="train"]
        p=np.load(name+"-pred.npz")
        t=np.load(name+"-triple.npz")
        q=p["p"]
        all_ids["pairs"].extend(p["group"].tolist())
        all_ids["triples"].extend(t["group"].tolist())
        for k in p.files:
            if p[k].shape==p["y"].shape and k!="y":
                add("pairs",k,fc.loss(p["y"],p[k]))
        mix=np.load(name+"-mixture.npz")
        add("pairs","Dirichlet mixture",fc.loss(p["y"],mix["q"]))
        add("pairs","CellTag fixed cloud",fc.loss(p["y"],fc.covariance_model(q,ytr,.25,.2,False)))
        add("pairs","CellTag fixed uniform",fc.loss(p["y"],fc.fate_specific(q,.18)))
        swapped = np.mean([fc.loss(p["y"], np.roll(p["balanced fate cloud"],j,axis=0)) for j in range(1,len(q))], axis=0)
        add("pairs","swapped origin",swapped)
        for k in t.files:
            if t[k].shape==t["y"].shape and k!="y":
                add("triples",k,fc.loss(t["y"],t[k]))
        gf,gw=triples.templates(ytr,.25,.2)
        add("triples","CellTag fixed cloud",fc.loss(t["y"],triples.scaled(t["p"],gf,gw)))
        add("triples","CellTag fixed uniform",fc.loss(t["y"],np.stack([triples.dm(v,.18) for v in t["p"]])))
        trip=t["balanced fate cloud"]
        add("triples","swapped origin",np.mean([fc.loss(t["y"],np.roll(trip,j,axis=0)) for j in range(1,len(trip))], axis=0))
        items=np.array(list(itertools.combinations_with_replacement(range(len(lab)),3))).T
        mult=np.array([len(set(itertools.permutations(z))) for z in items.T])
        obs=t["y"][(slice(None),)+tuple(items)]*mult[None,:]
        for k, name0 in (("compressed_common","common"),("compressed_direct","RNA direct joint"),("compressed_neighbor","nearest empirical triples")):
            add("triples",name0,fc.loss(obs,t[k]/mult[None,:]))
    combined={}
    for typ, vals in per.items():
        assert len(all_ids[typ])==len(set(all_ids[typ]))
        n=len(all_ids[typ]); rr=np.random.default_rng(883).integers(n,size=(10000,n))
        cand=np.asarray(vals["balanced fate cloud"])
        combined[typ]={"n":n,"mean":{k:float(np.mean(v)) for k,v in vals.items()},
                       "paired_conditional_intervals":{}}
        for k,v in vals.items():
            dv=cand-v
            iv=np.quantile(dv[rr].mean(1), [.025,.975])
            combined[typ]["paired_conditional_intervals"][k]=[float(dv.mean()),*iv.tolist()]
        np.savez_compressed("per-"+typ+".npz",group=all_ids[typ],**vals)
    save("summary.json",combined)
    return combined


if __name__ == "__main__":
    base=Path("biddy").resolve()
    out={}
    for day in (9,12):
        out[str(day)]=score(base,day)
        save(base/"aggregate.json",out)
