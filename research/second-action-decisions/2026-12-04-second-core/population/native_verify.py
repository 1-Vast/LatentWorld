"""Recompute native holdout losses directly from the packed raw targets."""
import json
from pathlib import Path
import numpy as np
import torch
from src.world import training
from src.world.data import Archive
from native_pretrain import ROOT


def main():
    a=Archive(ROOT/"large/temporal/edges.npz","endpoint")
    paths=[p[j:j+2] for p in a.trajectories if a.splits[p[0]]=="test" for j in range(len(p)-1)]
    x,y=np.array(paths).T
    masks=a.data["target_observed"][y]
    groups=a.groups[x];panels=a.data["background_id"][x]
    truth=np.array([a.data["target_x"][j,a.data["target_valid"][j]].mean(0) for j in y])
    result=json.loads(Path("native-temporal.json").read_text());rep=Path(Path("replay-dir.txt").read_text().strip())
    largest=0.;raw=0.;mxpred=0.;mxparam=0.;na=0;nt=0
    for tag,data in result.items():
        name=tag.replace(" ","-")
        with np.load("native-"+name+".npz") as z,np.load(rep/("native-"+name+".npz")) as b:
            assert set(z)==set(b)
            np.testing.assert_array_equal(z["groups"],groups)
            raw=max(raw,float(np.max(np.abs((z["truth"]-truth)[masks]))))
            for k in z.files:
                na+=1
                if np.issubdtype(z[k].dtype,np.floating):mxpred=max(mxpred,float(abs(z[k]-b[k]).max()))
                else:np.testing.assert_array_equal(z[k],b[k])
            for panel,results in data["results"].items():
                i=np.where(panels==panel)[0]
                for family,stats in results.items():
                    dif=np.array([np.mean((z[family][j,masks[j]]-truth[j,masks[j]])**2) for j in i])
                    score=np.sqrt(np.mean([dif[groups[i]==g].mean() for g in sorted(set(groups[i]))]))
                    largest=max(largest,abs(score-stats["rmse"]))
        f=name+".pt"
        w=torch.load(f,weights_only=True);v=torch.load(rep/f,weights_only=True)
        for k in w:
            nt+=1
            if w[k].is_floating_point():mxparam=max(mxparam,float((v[k]-w[k]).abs().max()))
            else:assert torch.equal(w[k],v[k])
    for f in ("tabula-parent.pt","random-parent.pt"):
        A=training.read(f)["world_state"];B=training.read(rep/f)["world_state"]
        for k in A:
            nt+=1
            if A[k].is_floating_point():mxparam=max(mxparam,float((A[k]-B[k]).abs().max()))
            else:assert torch.equal(A[k],B[k])
    z=dict(held_windows=len(x),max_raw_mean_difference=raw,max_score_difference=float(largest),
           replayed_from_native_static_bags=True,stage1_and_stage2_weight_tensors=nt,max_tensor_difference=mxparam,
           full_prediction_arrays=na,max_prediction_difference=mxpred)
    assert largest<1e-6 and mxpred<1e-6 and mxparam<1e-6
    Path("native-verification.json").write_text(json.dumps(z,indent=2));print(z)


if __name__=="__main__":main()
