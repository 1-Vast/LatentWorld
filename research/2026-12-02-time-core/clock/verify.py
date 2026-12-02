"""Verify every frozen origin/horizon and replay the public physical-clock entry points."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from run import HERE, dataset, pairs

PROJECT = HERE.parents[2]


def cli(*args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(PROJECT/"main.py"), *map(str,args)],
                   cwd=PROJECT, env=env, check=True, stdout=subprocess.DEVNULL)


def check():
    confirmed = json.loads((HERE/"test.json").read_text())
    dev = json.loads((HERE/"development.json").read_text())
    chosen = None
    for row in dev["rounds"]:
        assert row["parent"] == chosen
        value = np.mean([v/dev["denom"][k] for k,v in row["scores"].items()])
        assert abs(value-row["dev"]) < 1e-12 and (value < .998*row["before"]) == row["accept"]
        if row["accept"]:
            chosen=row["candidate"]
    assert chosen == dev["chosen"] and len(dev["rounds"]) == 10
    max_score=max_cli=max_unit=0.
    count=0
    with tempfile.TemporaryDirectory(prefix="lcw-clock-") as directory, np.load(HERE/"predictions.npz") as saved:
        tmp=Path(directory)
        for name in ("Cuomo","Jerber"):
            train,groups,x,g,t,genes=dataset(name,"test")
            ps=pairs(t)
            target=x[:,[j for i,j in ps]]
            for key,score in confirmed[name].items():
                pred=saved[f"{name}_{key}"]
                per=np.linalg.norm(pred-target,axis=-1)/np.sqrt(x.shape[-1])
                grouped=np.array([per[g==u].mean(axis=0) for u in np.unique(g)])
                h=np.array([j-i for i,j in ps])
                horizons=np.array([grouped[:,h==v].mean() for v in np.unique(h)])
                err=max(abs(horizons-score["horizon"]).max(), abs(horizons.mean()-score["macro"]))
                max_score=max(max_score,float(err))
                count+=1
            np.savez(tmp/"train.npz",histories=train,observation_days=t/24.,group_id=groups,
                     feature_names=genes,condition_id=name)
            cli("fit-compact","--data",tmp/"train.npz","--out",tmp/"clock.pt")
            cursor=0
            for i in range(len(t)-1):
                base=dict(initial=x[:,i],feature_names=genes,condition_id=name)
                outputs=[]
                for unit in ("days","hours"):
                    factor=24. if unit=="days" else 1.
                    np.savez(tmp/"q.npz",**base,**{"start_"+unit:t[i]/factor,
                             "elapsed_"+unit:np.diff(t[i:])/factor})
                    cli("predict-compact","--data",tmp/"q.npz","--checkpoint",tmp/"clock.pt","--out",tmp/"out.npz")
                    with np.load(tmp/"out.npz") as r:
                        np.testing.assert_allclose(r["forecast_mean_hours"],np.tile(t[i+1:],(len(x),1)))
                        outputs.append(r["expression_mean"])
                steps=outputs[0].shape[1]
                max_unit=max(max_unit,float(abs(outputs[0]-outputs[1]).max()))
                max_cli=max(max_cli,float(abs(outputs[0]-saved[name+"_chosen"][:,cursor:cursor+steps]).max()))
                cursor+=steps
    assert max_score<1e-10 and max_cli<1e-8 and max_unit<1e-10
    return dict(arrays=count,score_max=max_score,public_cli_max=max_cli,hour_day_max=max_unit)


if __name__=="__main__":
    print(json.dumps(check()))
