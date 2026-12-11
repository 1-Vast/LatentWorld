"""Separate pulse amplitude from the temporal shape of measured matched response curves."""
import argparse
import json
from pathlib import Path

import numpy as np


def rmse(x):
    return float(np.sqrt(np.mean(x*x)))


def main(args):
    with np.load(args.weights,allow_pickle=False) as w:
        ky,ka=w["rates"]
    # h=0 has ambiguous within-frame acquisition order. The tested interval is +1..+9.
    h=np.arange(1,10)
    kernel=(np.exp(-ky*h)-np.exp(-ka*h))/(ka-ky)
    kernel/=np.linalg.norm(kernel)
    items=[];excluded={}
    for path in sorted(args.transfers.glob("*_branches.npz")):
        field=path.name[:-len("_branches.npz")]
        with np.load(path,allow_pickle=False) as d:
            keys=[k[:-6] for k in d.files if k.startswith("fixed_") and k.endswith("_truth")
                  and k[len("fixed_"):-6].isdigit()]
            field_rows=0
            for k in keys:
                t,s,_=d[k+"_event"]
                if abs(int(t)-int(s))<21:
                    raise ValueError("Opposite target overlaps the deployment history; regenerate the transfer branches")
                ids=d[k+"_track"];truth=d[k+"_truth"][:,1:].astype(float)
                order=np.argsort(ids)
                # The two disjoint subsets are interlaced in author track-ID order.
                if len(order)<4:continue
                a,b=truth[order[::2]].mean(0),truth[order[1::2]].mean(0)
                pred=d[k+"_state_jump"][:,1:].astype(float).mean(0)
                res=pred-(pred@kernel)*kernel
                if np.max(np.abs(res))>1e-7:raise ValueError("State-jump forecast violates its one-kernel shape")
                items.append((field,k,d[k+"_event"],a,b,pred))
                field_rows+=1
            excluded[field]=len(keys)-field_rows
    if not items:raise ValueError("No independently splittable matched response pairs")
    args.out.mkdir(exist_ok=True,parents=True)
    fields=sorted({i[0] for i in items})
    report={}
    archive={"source_kernel":kernel}
    for field in fields:
        selected=[i for i in items if i[0]==field]
        others=[f for f in fields if f!=field]
        alt=None
        if others:
            average=np.mean([np.mean([(i[3]+i[4])/2 for i in items if i[0]==f],axis=0) for f in others],axis=0)
            if np.linalg.norm(average)>1e-8:alt=average/np.linalg.norm(average)
        records=[];spectra=[]
        for _,k,event,a,b,pred in selected:
            for name,cal,target in (("A",a,b),("B",b,a)):
                def projection(v):return (cal@v)*v
                exact=(target@kernel)*kernel
                models=dict(zero=np.zeros_like(target),frozen=pred,source_shape=projection(kernel),
                            empirical_half=cal,source_oracle=exact)
                if alt is not None:models["other_field_shape"]=projection(alt)
                records.append({key:float(np.mean((value-target)**2)) for key,value in models.items()})
                # Cross product has expectation equal to shared shape energy when both measurements
                # have independent, zero-mean errors. All cells still share a stimulus and imaging field.
                spectra.append([cal@target/len(h),(cal@kernel)*(target@kernel)/len(h)])
                for key,value in {"calibration":cal,"target":target,**models}.items():
                    archive[field+"_"+k+"_"+name+"_"+key]=value
        values=np.mean(spectra,axis=0)
        measures={k:float(np.sqrt(np.mean([r[k] for r in records]))) for k in records[0]}
        curve=np.mean([(i[3]+i[4])/2 for i in selected],axis=0)
        report[field]=dict(pairs=len(selected),missing_or_small=excluded[field],rmse=measures,
            mean_measured_curve_1_to_9=curve.tolist(),single_field_mean_shape_residual_rmse=rmse(curve-(curve@kernel)*kernel),
            cross_half_inner_product=float(values[0]),cross_half_in_source_shape=float(values[1]),
            cross_half_outside_source_shape=float(values[0]-values[1]),template_training_fields=others)
    np.savez_compressed(args.out/"shape_vectors.npz",**archive)
    (args.out/"summary.json").write_text(json.dumps({"fields":report,"source_kernel":kernel.tolist(),
        "scope":"Nondeployable shape diagnostics on matched pulse-minus-sham curves; other-field templates use target-study outcomes."},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("weights","transfers","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
