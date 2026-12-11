"""Re-score absolute RNA, true changes, branches, and the saved chronic states."""
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    meta=json.loads((path/"scores.json").read_text())
    largest_score=0.
    largest_replay=0.
    n_score,n_replay=0,0
    basal={}
    support={}
    platform_records=[]
    for f in meta["folds"]:
        with np.load(path/(f["key"]+".npz"),allow_pickle=False) as z:
            score=z["scoring"]
            truth=z["truth"][...,score]
            for name,reported in f["scores"].items():
                p=z["pred_"+name][...,score]
                error=p-truth
                branch=(p[:,1]-p[:,0])-(truth[:,1]-truth[:,0])
                assessed={"endpoint4":error[:,:,1],"endpoint1":error[:,:,0],
                          "real_change":(p[:,:,1]-p[:,:,0])-(truth[:,:,1]-truth[:,:,0]),
                          "branch4":branch[:,1],"branch1":branch[:,0],
                          "branch_change":branch[:,1]-branch[:,0],"exercise4":error[:,1,1]}
                for metric,val in assessed.items():
                    vals=(val**2).reshape(len(p),-1).mean(1)
                    largest_score=max(largest_score,float(np.max(abs(vals-reported[metric]))))
                    n_score+=len(vals)
                if "state_"+name in z.files:
                    stage=z["state_"+name]
                    result=np.einsum("ni,atij,jg->natg",stage,z["ops"],z["E"].T)+z["anchors"]
                    largest_replay=max(largest_replay,float(np.max(abs(result[...,score]-p))))
                    latent=np.einsum("ni,atij->natj",stage,z["ops"])
                    np.testing.assert_allclose(latent[:,:,1],latent[:,:,0]*z["rho"],atol=1e-12,rtol=0)
                    n_replay+=len(stage)*4
                if name in ("state_fitted","future_fitted"):
                    G=z["bridge_"+name]
                    np.testing.assert_allclose(z["z0"]@G,z["state_"+name],atol=1e-12,rtol=0)
                    baked=np.einsum("ij,atjk->atik",G,z["ops"])
                    result=z["anchors"]+np.einsum("ni,atij,jg->natg",z["z0"],baked,z["E"].T)
                    largest_replay=max(largest_replay,float(np.max(abs(result[...,score]-p))))
            if f["mode"] in ("donor","platform","donor_and_route"):
                actual=z["basal_truth"][:,score]
                mu0,mu1=z["basal_means"]
                rows={}
                for name in ("state_fitted","future_fitted","skip","fixed_half","state_fitted_update"):
                    basal_hat=(z["state_"+name]@z["E"].T+mu1)[:,score]
                    rows[name]=np.mean((basal_hat-actual)**2,axis=1).tolist()
                rows["raw_carry"]=np.mean((z["basal_origin"][:,score]-actual)**2,axis=1).tolist()
                rows["mean_shifted_carry"]=np.mean(((z["basal_origin"]+mu1-mu0)[:,score]-actual)**2,axis=1).tolist()
                rows["trained_mean"]=np.mean((mu1[score]-actual)**2,axis=1).tolist()
                basal.setdefault(f["mode"],[]).append(dict(test=f["test"],scores=rows))
                observed=truth[:,1]-truth[:,0]
                baseline=(z["anchors"][1]-z["anchors"][0])[:,score]
                residual=(observed-baseline).reshape(len(truth),-1)
                # Oracle uses held labels only to measure the reachable joint readout space.
                effect=z["ops"][1]-z["ops"][0]
                readout=np.concatenate([q@z["E"][score].T for q in effect],axis=1)
                best=np.linalg.lstsq(readout.T,residual.T,rcond=1e-10)[0].T@readout
                support.setdefault(f["mode"],[]).append((float(np.mean((residual-best)**2)),
                                                         float(np.mean(residual**2))))
            if f["mode"]=="platform":
                k=f["platform"][0]
                models={m:z["pred_"+m][0,1,1,score]-z["pred_"+m][0,0,1,score] for m in
                        ("stage_mean","state_fitted","future_fitted","skip","template_plus_start","direct_rbf_open")}
                # Stored order is role then horizon; both records on a held platform use the same training fold.
                platform_records.append((k,z["genes"][score].tolist(),truth[0,1,1]-truth[0,0,1],models))
    own_swap={}
    for k in sorted({p[0] for p in platform_records}):
        rows=[r for r in platform_records if r[0]==k]
        assert all(r[1]==rows[0][1] for r in rows)
        actual=np.stack([r[2] for r in rows])
        n=len(rows)
        own_swap[k]={}
        for m in rows[0][3]:
            pp=np.stack([r[3][m] for r in rows])
            e=np.mean((pp[None,:,:]-actual[:,None,:])**2,axis=2)
            diff=e[~np.eye(n,dtype=bool)].mean()-np.diag(e).mean()
            identity=2*np.sum((pp-pp.mean(0))*(actual-actual.mean(0)))/((n-1)*actual.shape[1])
            np.testing.assert_allclose(diff,identity,atol=1e-12,rtol=0)
            own_swap[k][m]=float(diff)
    assert max(largest_score,largest_replay)<2e-12
    aggregate={m:{name:float(np.sqrt(np.mean([r["scores"][name][0] for r in rows])))
                  for name in rows[0]["scores"]} for m,rows in basal.items()}
    reachable={m:1-float(np.sum([r[0] for r in rows])/np.sum([r[1] for r in rows]))
               for m,rows in support.items()}
    return dict(scores_recomputed=n_score,states_replayed=n_replay,max_score_error=largest_score,max_replay=largest_replay,
                chronic_basal_rmse=aggregate,held_platform_own_advantage_mse=own_swap,
                joint_branch_oracle_explainable_fraction=reachable)


if __name__=="__main__":
    print(json.dumps(read(Path(sys.argv[1])),indent=2))
