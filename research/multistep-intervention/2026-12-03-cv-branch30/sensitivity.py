"""After the main test: repeat all possible holdout pairs; matched simplicity checks."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import torch
from study import Fold, read
from study_cv import COMMON, DIRECT, SPECS, controls, diff, err, save, sha
from branch_transition import BranchTransition
from types import SimpleNamespace

SIMPLE = list(itertools.product((0,.5,1),(.05,.2,.6,1.),(0,.1,.4,1.)))


def main(hist,out,lock):
    torch.set_num_threads(1)
    d=read(SimpleNamespace(annotation=hist/"GSE289836_barcode_mappings_true_annotated.csv.gz",
                           counts=hist/"iris_condition_counts.npz"))
    branches=d["branches"]
    out.mkdir(parents=True,exist_ok=True)
    bank={}
    def bank_for(held):
        held=tuple(sorted(held))
        if held in bank:
            return bank[held]
        m=BranchTransition(Fold(d,[g for g in d["linked"] if g not in held]),
                           lock.parent/"fits"/"_".join(map(str,held)))
        f=m.f
        z=m.z
        initial=m.original(z,"open")
        raw=m.native(z,"open")
        com,direct=controls(m)
        simple=[amp*((1-mix)*f.base+mix*m.main)+gain*raw for mix,amp,gain in SIMPLE]
        series=[(initial,[m.atom(s,z,"open") for s,_ in SPECS]),
                (initial,[m.atom(s,z,"open",ordinary_pca=True) for s,_ in SPECS]),
                (m.original(np.broadcast_to(m.center,z.shape),"reference"),
                 [m.atom(s,z,"open",no_state=True) for s,_ in SPECS])]
        result={}
        for g in held:
            conv=lambda p: diff(f,p,g)
            result[g]=(conv(f.y),[(conv(p),np.stack([conv(q) for q in qs])) for p,qs in series],
                       [[conv(q) for q in family] for family in (simple,com,direct)])
        bank[held]=result
        return result

    keys=list(itertools.combinations(branches,2))
    decisions={}
    for idx,held in enumerate(keys):
        vs=[v for v in branches if v not in held]
        panels=[bank_for((*held,v))[v] for v in vs]
        chosen=[]
        for typ in range(3):
            inc=[b[1][typ][0] for b in panels]
            loss=lambda pp: np.mean([err(q,b[0]) for q,b in zip(pp,panels)])
            best=loss(inc)
            path=[]
            for n,(_,alpha) in enumerate(SPECS):
                q=[(1-alpha)*p+alpha*b[1][typ][1][n] for p,b in zip(inc,panels)]
                if loss(q)<best-1e-8:
                    path.append(n)
                    best,inc=loss(q),q
            chosen.append(path)
        ctrl=[]
        for k in range(3):
            dev=np.mean([[err(q,b[0]) for q in b[2][k]] for b in panels],axis=0)
            ctrl.append(int(np.argmin(dev)))
        decisions[str(idx)]=dict(held=list(map(int,held)),paths=chosen,controls=ctrl)
    save(out/"development.json",decisions)
    predictions={}
    results=[]
    for idx,held in enumerate(keys):
        choice=decisions[str(idx)]
        data=bank_for(held)
        for g in held:
            y,series,controls_=data[g]
            pred={"zero":y*0,"native":series[0][0]}
            for k,label in enumerate(("open","matched_pca","matched_no_state")):
                p,atoms=series[k]
                for n in choice["paths"][k]:
                    a=SPECS[n][1]
                    p=(1-a)*p+a*atoms[n]
                pred[label]=p
            for k,label in enumerate(("simple","common","direct")):
                pred[label]=controls_[k][choice["controls"][k]]
            key=f"f{idx}_g{g}"
            predictions[key+"_truth"]=y
            for label,p in pred.items():
                predictions[key+"_"+label]=p
            results.append(dict(prefix=int(g),fold=idx,scores={s:err(p,y) for s,p in pred.items()}))
    np.savez_compressed(out/"predictions.npz",**predictions)
    prefix={str(g):{k:float(np.mean([r["scores"][k] for r in results if r["prefix"]==g]))
                    for k in results[0]["scores"]} for g in branches}
    means={k:float(np.mean([v[k] for v in prefix.values()])) for k in results[0]["scores"]}
    save(out/"scores.json",dict(means=means,prefix=prefix,rows=results,
         parent_sha=sha(lock),development_sha=sha(out/"development.json")))
    print(means)

if __name__=="__main__":
    main(*(Path(s) for s in sys.argv[1:]))
