"""Apply the independent control unchanged to all held clones of the third study."""
import json
from pathlib import Path
import sys
import numpy as np
import lineage_control as control

ROOT=Path("/root/autodl-tmp/lcw_core_transport.bwEjGOBH/biddy")


def combine(day):
    source=ROOT/f"d{day}-testing"
    scores={}
    by_order={}
    for order in ("pairs","triples"):
        record=[]
        for fold in range(5):
            panel=f"Biddy-D{day}-fold{fold}"
            ref=np.load(source/(panel+("-pred.npz" if order=="pairs" else "-triple.npz")))
            new=np.load(panel+"-review.npz")
            assert np.array_equal(ref["group"], new["groups" if order=="pairs" else "test3"])
            for label,baseline in (
                ("fixed weights",new["pair" if order=="pairs" else "triple"]),
                ("uniform share",ref["uniform share" if order=="pairs" else "frozen DM"]),
                ("closest direct",ref["balanced empirical pairs" if order=="pairs" else "pairwise max entropy"])):
                old=control.fc.loss(ref["y"],ref["balanced fate cloud"])
                cmp=control.fc.loss(ref["y"],baseline)
                record.extend((g,label,o,c) for g,o,c in zip(ref["group"],old,cmp))
        metrics={}
        for label in ("fixed weights","uniform share","closest direct"):
            row=[(g,o,c) for g,l,o,c in record if l==label]
            gs=[g for g,_,_ in row]
            assert len(set(gs))==len(gs)
            a,b=np.array([[o,c] for _,o,c in row]).T
            rng=np.random.default_rng(5829)
            boot=rng.integers(len(row),size=(10000,len(row)))
            delta=a-b
            metrics[label]=[float(a.mean()),float(b.mean()),float(delta.mean()),
                            *np.quantile(delta[boot].mean(1),[.025,.975]).tolist()]
        by_order[order]=list(gs)
        scores[order]={"n":len(gs),"metrics":metrics}
    return scores,by_order


if __name__=="__main__":
    if sys.argv[1]=="collect":
        out={}
        ids={}
        for day in (9,12):
            out[str(day)],ids[day]=combine(day)
        out["shared_clones"]={o:len(set(ids[9][o])&set(ids[12][o])) for o in ("pairs","triples")}
        Path("Biddy-review.json").write_text(json.dumps(out,indent=2))
        print(json.dumps(out,indent=2))
    else:
        day,fold=map(int,sys.argv[1:])
        panel=f"Biddy-D{day}-fold{fold}"
        control.SOURCE=ROOT/f"d{day}-testing"
        control.fc.ROOT=control.SOURCE
        result=control.main(panel)
        Path(panel+"-review.json").write_text(json.dumps(result,indent=2))
