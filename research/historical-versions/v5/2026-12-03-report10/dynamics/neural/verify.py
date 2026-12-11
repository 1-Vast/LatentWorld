"""Replay held-out neural forecasts independently in NumPy, including the stage mixture."""
import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np


def arrays(archive,path):
    with np.load(io.BytesIO(archive.extractfile(path).read()),allow_pickle=False) as z:
        return dict(z)


def replay(old,new,out):
    summaries=json.load(new.extractfile("results/scores.json"))
    receipt=json.load(new.extractfile("results/before-test.json"))
    maxdiff=0.
    score_diff=0.
    vectors=0
    dev_decisions=0
    for panel,info in summaries.items():
        for fold,summary in info["folds"].items():
            key=panel+"/"+fold
            base=arrays(old,"runs/"+key+"/open_model.npz")
            parent=arrays(old,"runs/"+key+"/test.npz")
            result=arrays(new,"results/"+key+"/held.npz")
            np.testing.assert_array_equal(result["y"],parent["y"])
            w=arrays(new,"results/"+key+"/weights.npz")
            chosen=json.load(new.extractfile("results/"+key+"/select.json"))
            assert chosen["n_params"]==2160
            for item in chosen["runs"].values():
                assert item["selected"]==int(min(item["dev"],key=lambda k:(item["dev"][k],int(k))))
                dev_decisions+=1
            x=result["x0"]
            ref=base["reference"]
            clock=base["clock_reference"][:-2]
            dist=(((x[:,None]-clock)/base["clock_scale"])**2).mean(-1)
            post=np.exp(-(dist-dist.min(1,keepdims=True))/(2*base["temperature"]))
            post/=post.sum(1,keepdims=True)
            for j,seed in enumerate(receipt["seeds"]):
                for route in ("open","direct"):
                    tag=f"{route}_{seed}_"
                    def update(a,s,h):
                        inp=np.column_stack((a,np.full(len(x),s/(len(ref)-1)),np.full(len(x),h/48)))
                        hidden=np.tanh(inp @ w[tag+"hidden.weight"].T+w[tag+"hidden.bias"])
                        return a+hidden @ w[tag+"head.weight"].T+w[tag+"head.bias"]
                    mid=np.zeros_like(x)
                    final=np.zeros_like(x)
                    for s in range(len(ref)-2):
                        a=x-ref[s]
                        m=update(a,s,24)
                        f=update(m,s+1,24) if route=="open" else update(a,s,48)
                        mw=post[:,s,None]
                        mid+=mw*(m+ref[s+1])
                        final+=mw*(f+ref[s+2])
                    maxdiff=max(maxdiff,np.max(np.abs(mid-result[route+"_middle"][j])),
                                np.max(np.abs(final-result[route][j])))
                    vectors+=2*len(x)
                    rmse=np.mean(np.sqrt(np.mean((final-result["y"])**2,axis=1)))
                    score_diff=max(score_diff,abs(rmse-summary[f"{route}_{seed}"]))
    assert maxdiff<5e-6 and score_diff<1e-6
    data=dict(replayed_vectors=vectors,development_checkpoints=dev_decisions,
              max_prediction_difference=float(maxdiff),max_fold_seed_rmse_difference=float(score_diff),
              cpu_seconds_for_development=receipt["elapsed_seconds"],torch_version=receipt["torch"])
    out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("historical",type=Path)
    p.add_argument("neural",type=Path)
    p.add_argument("receipt",type=Path)
    a=p.parse_args()
    with tarfile.open(a.historical) as old,tarfile.open(a.neural) as new:
        replay(old,new,a.receipt)
