"""Fixed-marginal matching ablation with real held-out future expression."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"2026-12-01-predictive-state"


def fit(x,y):
    center=x.mean(0)
    target=y.mean(0)
    weights=np.linalg.solve((x-center).T@(x-center)+np.eye(x.shape[1]),(x-center).T@(y-target))
    return lambda query:(query-center)@weights+target


def main():
    d=np.load(OLD/"panel.npz")
    train=np.flatnonzero(d["labels"]=="train")
    test=np.flatnonzero(d["labels"]=="test")
    x=d["draws"].mean(2).astype(float)
    y=d["means"]
    raw=d["draws"][train,:2].reshape(-1,16).astype(float)
    representations={"rna":(np.zeros(16),np.eye(16)),
        "cuomo_static":(raw.mean(0),np.linalg.svd(raw-raw.mean(0),full_matrices=False)[2][:8].T)}
    if (HERE/"census.npz").exists():
        census=np.load(HERE/"census.npz")["expression"][:len(raw)]
        representations["census_static"]=(census.mean(0),np.linalg.svd(census-census.mean(0),full_matrices=False)[2][:8].T)
    predictions={}
    rows=[]
    for name,(center,basis) in representations.items():
        state=(x-center)@basis
        # A clean unpaired model uses only stage marginal displacements, and
        # contains no arbitrary source-target matching.
        means=[state[train,t].mean(0) for t in range(3)]
        for fraction in (0.,.25,.5,1.):
            for seed in (7,17,29,43,59):
                rng=np.random.default_rng(seed)
                retained=rng.permutation(len(train))[:int(round(len(train)*fraction))]
                if len(retained):
                    a=np.concatenate([state[train[retained],t]-means[t] for t in (0,1)])
                    b=np.concatenate([state[train[retained],t+1]-means[t+1] for t in (0,1)])
                    slope=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@b)
                else:
                    slope=np.zeros((state.shape[-1],state.shape[-1]))
                first=means[1]+(state[test,0]-means[0])@slope
                for path,origin in (("open",first),("restart",state[test,1])):
                    pred=(means[2]+(origin-means[1])@slope)@basis.T+center
                    predictions[f"{name}_clean_{fraction}_{seed}_{path}"]=pred
                    for unit in np.unique(d["unit"][test]):
                        use=d["unit"][test]==unit
                        rows.append(dict(representation=name+"_clean",fraction=fraction,seed=seed,path=path,unit=str(unit),
                            rmse=float(np.sqrt(np.mean((pred[use]-y[test,2][use])**2)))))
        for fraction in (1.,.5,.25,0.):
            for seed in (7,17,29,43,59):
                rng=np.random.default_rng(seed)
                retained=rng.permutation(len(train))[:int(round(len(train)*fraction))]
                rest=np.setdiff1d(np.arange(len(train)),retained)
                permutation=np.arange(len(train))
                if len(rest)>1:
                    order=rng.permutation(rest)
                    permutation[order]=np.roll(order,1)
                predictors=[]
                targets=[]
                for stage in (0,1):
                    predictors.append(np.column_stack([state[train,stage],np.full(len(train),stage)]))
                    targets.append(state[train[permutation],stage+1])
                model=fit(np.concatenate(predictors),np.concatenate(targets))
                first=model(np.column_stack([state[test,0],np.zeros(len(test))]))
                for path,origin in (("open",first),("restart",state[test,1])):
                    pred=model(np.column_stack([origin,np.ones(len(test))]))@basis.T+center
                    key=f"{name}_{fraction}_{seed}_{path}"
                    predictions[key]=pred
                    for unit in np.unique(d["unit"][test]):
                        use=d["unit"][test]==unit
                        rows.append(dict(representation=name,fraction=fraction,seed=seed,path=path,unit=str(unit),
                                         rmse=float(np.sqrt(np.mean((pred[use]-y[test,2][use])**2)))))
    for name,pred in (("stage",np.broadcast_to(y[train,2].mean(0),y[test,2].shape)),
                      ("direct",fit(x[train,0],y[train,2])(x[test,0]))):
        predictions[name]=pred
        for unit in np.unique(d["unit"][test]):
            use=d["unit"][test]==unit
            rows.append(dict(representation=name,fraction=1.,seed=0,path="direct",unit=str(unit),
                             rmse=float(np.sqrt(np.mean((pred[use]-y[test,2][use])**2)))))
    result=dict(rows=rows,census_available="census_static" in representations,train=len(train),test=len(test),
                normalization_note="Cuomo original normalized RNA versus Census raw_sum CP10k if available")
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(HERE/"predictions.npz",test_rows=test,**predictions)
    for name in representations:
        for fraction in (1.,.5,.25,0.):
            print(name,fraction,{p:float(np.mean([r["rmse"] for r in rows if r["representation"]==name
                  and r["fraction"]==fraction and r["path"]==p])) for p in ("open","restart")})


if __name__=="__main__":main()
