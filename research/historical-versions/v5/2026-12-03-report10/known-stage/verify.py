"""Independent audit from plate profiles, including the linear solve and probit score."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("features",type=Path)
    args=p.parse_args()
    path=args.out
    with np.load(args.panel,allow_pickle=False) as source:
        index={x:i for i,x in enumerate(source["genes"])}
        genes=json.loads(args.features.read_text(encoding="utf-8"))["genes_in_prior_order"]
        dense=source["rep"][..., [index[g] for g in genes]].astype(float)
        dense=(dense-dense.mean(axis=-1,keepdims=True))/dense.std(axis=-1,keepdims=True)
        plate_ids=source["plate_ids"].astype(str)
        values=np.take_along_axis(dense,np.argsort(plate_ids,axis=2)[...,None],axis=2)
        ids=source["ids"].astype(str)
        groups=source["culture_ids"].astype(str)
        donors=source["donor_ids"].astype(str)
    roles=json.loads((path/"development.json").read_text(encoding="utf-8"))
    rows=json.loads((path/"scores.json").read_text(encoding="utf-8"))["rows"]
    expected={(r["culture"],r["start_h"],r["method"]):r for r in rows}
    worst={"raw_plates":0.,"ridge":0.,"scores":0.,"swap":0.}
    n=0
    bypass=[]
    with np.load(path/"predictions.npz",allow_pickle=False) as archive:
        for fold in roles["folds"]:
            group=fold["test"]
            stage=fold["start_h"]//24
            key=fold["key"]+"__"
            train=np.flatnonzero(np.isin(ids,fold["training_ids"]))
            where={x:i for i,x in enumerate(ids)}
            test=np.asarray([where[x] for x in archive[key+"ids"]])
            dev=[where[x] for x in fold["development_ids"]]
            assert not(set(donors[test])&set(donors[train]) or set(donors[dev])&set(donors[train])
                       or set(donors[test])&set(donors[dev]))
            assert group not in groups[train]
            origin=values[test,stage]
            middle=values[test,stage+1]
            target=middle.mean(axis=1)[:,None]-origin[:,::-1]
            worst["raw_plates"]=max(worst["raw_plates"],float(abs(origin-archive[key+"x"]).max()),
                                    float(abs(target-archive[key+"target"]).max()))
            X=values[train,stage].reshape(-1,64)
            Y=(values[train,stage+1].mean(axis=1)[:,None]-values[train,stage,::-1]).reshape(-1,64)
            g=groups[train].repeat(2)
            w=np.asarray([1/np.sum(g==v) for v in g]); w/=w.sum()
            xm=np.average(X,axis=0,weights=w); ym=np.average(Y,axis=0,weights=w)
            A=(X-xm)*np.sqrt(w[:,None]); B=(Y-ym)*np.sqrt(w[:,None])
            penalty=((A*A).sum()/64)*fold["ridge_penalty"]
            coeff=np.linalg.lstsq(np.vstack((A,np.sqrt(penalty)*np.eye(64))),
                                  np.vstack((B,np.zeros((64,64)))),rcond=None)[0]
            worst["ridge"]=max(worst["ridge"],float(abs(ym+(origin-xm)@coeff-archive[key+"ridge"]).max()))
            fixed_coef=np.linalg.lstsq(np.vstack((A,np.sqrt(4*(A*A).sum()/64)*np.eye(64))),
                                       np.vstack((B,np.zeros((64,64)))),rcond=None)[0]
            base=ym+(origin-xm)@fixed_coef
            baseline_error=float(np.square(base-target).mean())
            neural_error=float(np.square(archive[key+"mlp"]-target).mean())
            bypass.append(dict(culture=group,start_h=stage*24,base_mse=baseline_error,
                               mlp_mse=neural_error,gain=baseline_error-neural_error))
            layouts=[tuple(x) for x in archive[key+"layout"]]
            for method in ["ridge","mlp",*[f"mlp_seed_{s}" for s in roles["seed_list"]]]:
                pred=archive[key+method]
                gold=expected[group,fold["start_h"],method]
                val=float(np.linalg.norm(pred-target)**2/target.size)
                wrong=[]
                for i,layout in enumerate(layouts):
                    others=[j for j,z in enumerate(layouts) if z==layout and j!=i]
                    if others:
                        wrong.append(np.mean([(np.square(pred[j]-target[i])-np.square(pred[i]-target[i])).mean()
                                             for j in others]))
                worst["scores"]=max(worst["scores"],abs(val-gold["mse"]))
                if wrong:
                    worst["swap"]=max(worst["swap"],abs(np.mean(wrong)-gold["swap_gain"]))
                n+=1
    (path/"nonlinearity.json").write_text(json.dumps(dict(rows=bypass,summary={
        str(t):{k:float(np.mean([r[k] for r in bypass if r["start_h"]==t]))
                for k in ("base_mse","mlp_mse","gain")} for t in (0,24)}),indent=2)+"\n",encoding="utf-8")
    obs_rows=json.loads((path/"observation.json").read_text(encoding="utf-8"))["rows"]
    m=0
    worst["observation"]=0.
    with np.load(path/"observation-predictions.npz",allow_pickle=False) as obs:
        for row in obs_rows:
            stage=row["start_h"]//24
            key=f'{row["culture"]}_{stage}__'
            test=np.asarray([where[x] for x in obs[key+"ids"]])
            target=np.nanmean(values[test,stage+2],axis=1)[:,None]
            worst["raw_plates"]=max(worst["raw_plates"],float(abs(target-obs[key+"y"]).max()))
            for how in ("open","measured"):
                mu,sd=obs[key+how],obs[key+how+"_sd"]
                z=(target-mu)/sd
                ll=sd*(z*(2*norm.cdf(z)-1)+2*norm.pdf(z)-np.pi**-.5)
                for name,number in (("crps",ll.mean()),("mse",np.square(mu-target).mean()),
                                    ("cover80",np.mean(abs(z)<norm.ppf(.9))),
                                    ("width80",2*norm.ppf(.9)*np.mean(sd))):
                    worst["observation"]=max(worst["observation"],abs(number-row[how+"_"+name]))
                    m+=1
    assert max(worst.values()) < 1e-11, worst
    result=dict(verified_change_model_fold_stage_scores=n,verified_observation_model_scores=m,
                folds=len(roles["folds"]),max_absolute_discrepancy=worst)
    (path/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
