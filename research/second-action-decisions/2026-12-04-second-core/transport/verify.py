"""Validate donor folds, omitted time horizons, exact recurrence and reproducibility."""
from pathlib import Path
import json
import numpy as np
import schedule as s


def run(name):
    d=dict(np.load(name+".npz"));tt=d["times"]; group=d["groups"];don=d["don"];roles=d["roles"]
    data=d["data"];present=np.isfinite(data[:,:,0])
    i,m,j=[list(tt).index(v) for v in s.TASK[name]];held=tt[j]-tt[i]
    idx=np.arange(len(don))
    if name=="Cuomo":
        splits=[(idx[roles=="train"],idx[roles=="test"])]
    else:
        f=s.fold_groups(don)
        splits=[(idx[(f!=v)&(roles=="A")],idx[f==v]) for v in np.unique(f)]
    oracle=[];max_reconstruction=0.;max_open_change=0.;options=0;max_rotation=0.;repeat={}
    scores=json.loads(Path(name+"-result.json").read_text())
    with np.load(name+"-pred.npz") as pred,np.load(Path("../rerun")/(name+"-pred.npz")) as rep:
        assert set(pred.files)==set(rep.files) and all(np.array_equal(pred[z],rep[z],equal_nan=True)
                 if pred[z].dtype.kind in "fci" else np.array_equal(pred[z],rep[z]) for z in pred.files)
        nr=len(pred.files);offset=0;max_score=0.
        for k,n in scores["primary_RMSE"].items():
            if k=="single swapped first reorientation":err=pred["swap_rmse"]
            else:err=np.linalg.norm(pred[k]-pred["y"],axis=1)/np.sqrt(pred["y"].shape[1])
            gs=pred["groups"];ok=(pred["role"]!="B")&np.isfinite(err)
            ans=np.mean([err[ok&(gs==g)].mean() for g in sorted(set(gs[ok]))])
            if n is not None:max_score=max(max_score,abs(float(ans)-n))
        for v,(tr,te) in enumerate(splits):
            te=te[present[te,i]&present[te,m]&present[te,j]]
            assert not set(don[tr])&set(don[te]);ref=s.Reference(d,tr,held)
            assert not any(tt[b]-tt[a]==held for a,b in ref.allowed)
            best=scores["outer_configs"][v];k,rate=map(float,best["path"].split("/"))
            qbasis=np.linalg.qr(ref.u.T,mode="reduced")[0]
            # Build the path product independently in a small tangent frame.
            prod=np.eye(qbasis.shape[1]); dots=[] 
            for l in range(i,j):
                u=ref.u[l]@qbasis; w=ref.u[l+1]@qbasis
                co=np.clip(w@u,-1,1);delta=w-co*u;norm=np.linalg.norm(delta)
                if norm<1e-11:
                    assert co>0
                    continue
                v2=delta/norm;angle=k*np.arctan2(norm,co)
                so,co=np.sin(angle),np.cos(angle)
                mat=np.eye(len(u))+(co-1)*(np.outer(u,u)+np.outer(v2,v2))+so*(np.outer(u,v2)-np.outer(v2,u))
                prod=prod@mat
            max_rotation=max(max_rotation,float(abs(prod@prod.T-np.eye(len(prod))).max()))
            r=d["data"][te,i]-ref.mu[i]
            exact=(r+(r@qbasis@(prod-np.eye(len(prod))))@qbasis.T)*np.exp(-rate*held/ref.span)+ref.mu[j]
            max_reconstruction=max(max_reconstruction,float(abs(exact-pred["path"][offset:offset+len(te)]).max()))
            repl={**d,"data":d["data"].copy()}
            repl["data"][te,m:]=0.
            alt=s.Reference(repl,tr,held)
            orig={(fam,code):a for fam,code,a in ref.predictions(d["data"][te,i],i,j,best)}
            check={(fam,code):a for fam,code,a in alt.predictions(d["data"][te,i],i,j,best)}
            max_open_change=max(max_open_change,max(float(abs(orig[p]-check[p]).max()) for p in orig));options+=len(orig)
            offset+=len(te)
    return {"exact_replay_arrays":nr,"independent_score_max_difference":max_score,"path_equals_reduced_single_matrix_max_difference":max_reconstruction,
            "rotation_orthogonality_max_difference":max_rotation,"held_future_poisoned_configurations":options,"max_open_loop_change":max_open_change}


if __name__=="__main__":
    result={k:run(k) for k in ("tcell","heart","Cuomo")}
    assert max(v["independent_score_max_difference"] for v in result.values())<1e-10
    assert max(v["path_equals_reduced_single_matrix_max_difference"] for v in result.values())<1e-10
    assert max(v["max_open_loop_change"] for v in result.values())==0.
    Path("audit.json").write_text(json.dumps(result,indent=2))
