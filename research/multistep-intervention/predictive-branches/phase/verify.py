"""Audit every molecular and timing score from each saved distribution and source RNA."""
import argparse
import json
from pathlib import Path

import numpy as np


def replay(path,source,name,split,per_group=False):
    roles=source[name+"_split"]==split
    x=source[name+"_x"][roles]
    groups=source[name+"_group"][roles]
    axis=np.r_[0.,np.cumsum(source[name+"_hours"].astype(float))]
    accum={}
    separate={}
    with np.load(path) as r:
        for idx in range(sum(k.endswith("_p") for k in r.files)):
            read=lambda k:r[f"{idx}_{k}"]
            i,steps=int(read("start")),int(read("length"))
            p=read("p")
            choices=np.array([k for k in range(len(axis)-steps)
                              if np.allclose(np.diff(axis[k:k+steps+1]),np.diff(axis[i:i+steps+1]))])
            np.testing.assert_array_equal(choices,read("stages"))
            np.testing.assert_array_equal(groups,read("groups"))
            np.testing.assert_array_equal(x[:,i+steps],read("labels"))
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-12)
            assert p.min()>=0
            dates=axis[choices]
            golden=np.broadcast_to(choices==i,p.shape).astype(float)
            methods={"soft":p,"hard":np.eye(len(choices))[p.argmax(1)],"known":golden,
                     "uniform":np.full(p.shape,1./len(choices))}
            for method,mass in methods.items():
                prediction=(read("forecasts")*mass[:,:,None]).sum(1)
                errors=((prediction-x[:,i+steps])**2).mean(1)**.5
                quantiles=np.array([[dates[np.searchsorted(row.cumsum(),k)] for k in (.1,.9)] for row in mass])
                ms=dict(rmse=errors,brier=((mass-golden)**2).sum(1),mae_hours=abs((mass*dates).sum(1)-axis[i]),
                        coverage80=(quantiles[:,0]<=axis[i])&(quantiles[:,1]>=axis[i]),
                        width80_hours=np.diff(quantiles).ravel())
                keys=["all","step"+str(steps)]
                if len(choices)>1:keys+=["ambiguous","ambiguous_step"+str(steps)]
                for key in keys:
                    for g in np.unique(groups):
                        for metric,v in ms.items():
                            value=float(v[groups==g].mean())
                            accum.setdefault((key,method,metric),[]).append(value)
                            if per_group:separate.setdefault((str(g),key,method,metric),[]).append(value)
    return {k:float(np.mean(v)) for k,v in accum.items()}, {"/".join(k):float(np.mean(v)) for k,v in separate.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    table=json.loads((args.out/"scores.json").read_text())
    ledger=json.loads((args.out/"development.json").read_text())
    source=np.load(args.archive/"development-panels.npz")
    n=0
    diff=0.
    details={}
    previous=None
    best=None
    for item in ledger["rounds"]:
        a,_=replay(args.out/f"dev-{item['round']:02d}.npz",source,"Cuomo","dev")
        objective=np.mean([a["ambiguous","soft",m]/a["ambiguous","uniform",m] for m in ("brier","rmse")])
        accepted=best is None or best-objective>=.0001
        assert item["accepted"]==accepted and item["parent"]==previous
        diff=max(diff,abs(item["objective"]-objective))
        if accepted:previous,best=item["round"],objective
        n+=1
    assert previous==ledger["selected"] and n==21
    for tag,rows in table.items():
        name=tag.split("-")[0]
        actual,details[tag]=replay(args.out/(tag+".npz"),source,name,"test",True)
        for (subset,method,metric),v in actual.items():
            diff=max(diff,abs(rows["scores"][subset][method][metric]-v))
            n+=1
    assert diff<1e-10,diff
    (args.out/"groups.json").write_text(json.dumps(details,indent=2)+"\n")
    receipt=dict(scored_values_and_objectives=n,maximum_difference=diff,selected_round=previous,
                 development_candidates=21,held_files=len(table))
    (args.out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt,flush=True)


if __name__=="__main__":
    main()
