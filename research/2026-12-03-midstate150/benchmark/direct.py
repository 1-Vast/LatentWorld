"""Direct endpoint from vehicle plus train-only drug responses, with an optional RNA kernel correction."""
import argparse
import json
from pathlib import Path

import numpy as np
from paper_panel import ARCHIVE, PaperPanel
from kaggle import KagglePanel


def assemble(panel, train_lines, columns):
    records = []
    for line in train_lines:
        for donor in sorted(set(panel.obs["replicate"][panel.cell==line])):
            group = (panel.cell==line)&(panel.obs["replicate"]==donor)
            ctl = np.flatnonzero(group&(panel.action=="control"))
            if not len(ctl):
                continue
            base = panel.expression[ctl].mean(0,dtype=np.float64)
            for drug in panel.drugs:
                ids = np.flatnonzero(group&(panel.action==drug))
                if len(ids):
                    delta=panel.expression[ids].mean(0,dtype=np.float64)-base
                    records.append((line,drug,base[columns],delta))
    return records


def predict(panel, records, held, columns, strength):
    # The model shares a linear state term across drugs and allows an additional
    # state-by-drug term. The actual held control supplies the absolute anchor.
    lines=np.array([r[0] for r in records])
    drugs=np.array([r[1] for r in records])
    x=np.stack([r[2] for r in records])
    y=np.stack([r[3] for r in records])
    means={a: np.mean([y[(drugs==a)&(lines==l)].mean(0) for l in np.unique(lines[drugs==a])],0)
           for a in np.unique(drugs)}
    ids=np.flatnonzero((panel.cell==held)&(panel.action=="control"))
    base=panel.expression[ids].mean(0,dtype=np.float64)
    states=x-x.mean(0)
    center=np.maximum(x.std(0),.05)
    states/=center
    test=(base[columns]-x.mean(0))/center
    gram=(states@states.T/max(1,len(columns)))*(1.0+(drugs[:,None]==drugs[None,:]))
    residual=y-np.stack([means[a] for a in drugs])
    coefs=None if strength==0 else np.linalg.solve(gram+strength*np.eye(len(records)),residual)
    result={}
    for a in means:
        p=base+means[a]
        if coefs is not None:
            query=(states@test/max(1,len(columns)))*(1.0+(drugs==a))
            p=p+query@coefs
        result[a]=p
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kaggle",type=Path)
    ap.add_argument("--verified",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    schema=ARCHIVE.parent/"fusion/schema.npz"
    p=KagglePanel(args.kaggle,schema,args.verified) if args.kaggle else PaperPanel()
    axes,_=p.overlap(np.load(schema)["gene"])
    choices=(0.,.1,1.,10.,100.)
    preds={}
    decision={}
    for held in p.lines:
        lines=[l for l in p.lines if l!=held]
        losses={a:[] for a in choices}
        for dev in lines:
            train=[l for l in lines if l!=dev]
            records=assemble(p,train,axes)
            for alpha in choices:
                predictions=predict(p,records,dev,axes,alpha)
                vals=[]
                for drug,pred in predictions.items():
                    ids=(p.cell==dev)&(p.action==drug)
                    if ids.any():
                        actual=p.expression[ids].mean(0,dtype=np.float64)
                        vals.append(float(np.mean((pred-actual)**2)))
                if vals:losses[alpha].append(float(np.mean(vals)))
        best=min(choices,key=lambda v:np.mean(losses[v]))
        records=assemble(p,lines,axes)
        for a,v in predict(p,records,held,axes,best).items():
            preds[(held,a)]=v
        decision[held]=dict(training_contexts=lines,alpha=best,development={str(a):v for a,v in losses.items()})
    np.savez_compressed(args.out.with_suffix(".npz"),labels=p.labels,pred=np.stack([preds[g,a] for g,a in p.labels]))
    args.out.with_suffix(".json").write_text(json.dumps(decision,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
