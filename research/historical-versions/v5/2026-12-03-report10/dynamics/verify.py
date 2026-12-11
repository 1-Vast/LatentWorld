"""Recompute forecasts and development acceptance from the two portable archives."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np


class Bundle:
    def __init__(self,path):
        self.archive=tarfile.open(path,"r:gz")

    def data(self,name):
        return self.archive.extractfile(name).read()

    def json(self,name):
        return json.loads(self.data(name))

    def arrays(self,name):
        with np.load(io.BytesIO(self.data(name)),allow_pickle=False) as arrays:
            return dict(arrays)


def metric(x,y):
    return float(np.linalg.norm(x-y,axis=1).mean()/np.sqrt(y.shape[1]))


def verify(old,new):
    freeze=new.json("results/before-test.json")
    scores=new.json("results/scores.json")
    tests=0
    development=0
    error=0.
    rows={k:{"open":[],"direct":[]} for k in scores}
    for key,locked in freeze["folds"].items():
        panel,name=key.split("/")
        folder="results/"+key+"/"
        f=old.arrays("runs/"+key+"/open_model.npz")
        lock=old.json("runs/"+key+"/freeze.json")
        cfg=new.json(folder+"selection.json")
        assert hashlib.sha256(new.data(folder+"selection.json")).hexdigest()==locked
        d=new.arrays(folder+"development.npz")
        for role in ("open","direct"):
            pred=d[role+"_base"]
            acc=[]
            for i,r in enumerate(cfg[role]["rounds"],1):
                trial=d[f"{role}_r{i:02}"]
                old_cost,new_cost=metric(pred,d["y"]),metric(trial,d["y"])
                assert abs(old_cost-r["incumbent_rmse"])<1e-12
                assert abs(new_cost-r["candidate_rmse"])<1e-12
                assert bool(new_cost<old_cost-1e-12)==r["accepted"]
                np.testing.assert_allclose(np.abs(pred-trial).max(),r["max_change"],atol=1e-12)
                if r["accepted"]:
                    pred=trial
                acc.append([bool(r["accepted"]),bool(r["max_change"]>1e-12)])
                development+=1
            rows[panel][role].append(acc)
        w=new.arrays(folder+"maps.npz")
        out=new.arrays(folder+"held.npz")
        previous=old.arrays("runs/"+key+"/test.npz")
        assert set(out["ids"])==set(lock["roles"]["test"]) and not set(out["ids"])&set(d["ids"])
        np.testing.assert_array_equal(previous["y"],out["y"])
        ref=f["reference"]
        for i,x in enumerate(previous["x0"]):
            distances=np.mean(((f["clock_reference"][:-2]-x)/f["clock_scale"])**2,axis=1)
            weights=np.exp(-(distances-distances.min())/(2*f["temperature"]))
            weights/=weights.sum()
            for role in ("open","direct"):
                hold,mid=0.,0.
                for s,prob in enumerate(weights):
                    a=x-ref[s]
                    m=w[role+"_first"][s].T @ a
                    final=(w["open_second"][s].T @ m if role=="open" else m + w["direct_second"][s].T @ a)
                    hold+=prob*(ref[s+2]+final)
                    mid+=prob*(ref[s+1]+m)
                for got,expected in ((hold,out[role][i]),(mid,out[role+"_middle"][i])):
                    error=max(error,float(np.abs(got-expected).max()))
                    tests+=1
        metrics=scores[panel]["folds"][name]
        p=out["axes"] @ out["axes"].T
        for key2,item in metrics.items():
            residual=out[key2]-previous["y"]
            inside=residual @ p
            n=previous["y"].shape[1]
            m=lambda z: float(np.linalg.norm(z,axis=1).dot(np.linalg.norm(z,axis=1))/(len(z)*n))
            fresh=dict(rmse=metric(out[key2],previous["y"]),mse=m(residual),
                       inside=m(inside),outside=m(residual-inside))
            error=max(error,*[abs(v-item[k]) for k,v in fresh.items()])
            tests+=4
    assert error<1e-12
    decisions={p:{r:np.asarray(row,dtype=int).sum(0).tolist() for r,row in fields.items()} for p,fields in rows.items()}
    return dict(development_decisions=development,prediction_vectors_or_scores=tests,max_abs_difference=error,
                round_accept_and_changed_counts=decisions)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous",type=Path)
    parser.add_argument("result",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    obj=verify(Bundle(args.previous),Bundle(args.result))
    args.receipt.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
