"""Five fixed coarse-graining checks on an existing real population panel."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
PANEL=HERE.parents[1]/"2026-12-01-predictive-state/panel.npz"


def ridge(x,y):
    center=x.mean(0)
    scale=x.std(0).clip(min=1e-6)
    design=(x-center)/scale
    target=y.mean(0)
    weights=np.linalg.solve(design.T@design+np.eye(x.shape[1]),design.T@(y-target))
    return lambda query:(query-center)/scale@weights+target


def main():
    data=np.load(PANEL)
    x=data["draws"].astype(float)
    y=data["means"].astype(float)
    train=np.flatnonzero(data["labels"]=="train")
    test=np.flatnonzero(data["labels"]=="test")
    blocks=data["unit"][test]
    normalization=x[train,:2].reshape(-1,16)
    center=normalization.mean(0)
    scale=normalization.std(0).clip(min=1e-6)
    km=KMeans(n_clusters=8,n_init=10,random_state=832).fit((normalization-center)/scale)
    def features(cells,kind):
        standardized=(cells-center)/scale
        labels=km.predict(standardized.reshape(-1,16)).reshape(cells.shape[:2])
        membership=np.eye(8)[labels]
        proportions=membership.mean(1)
        moments=np.einsum("bnk,bng->bkg",membership,standardized)/cells.shape[1]
        logits=-((standardized[:,:,None,:]-km.cluster_centers_[None,None,:,:])**2).sum(-1)/16
        soft=np.exp(logits-logits.max(-1,keepdims=True))
        soft/=soft.sum(-1,keepdims=True)
        soft_proportion=soft.mean(1)
        soft_moments=np.einsum("bnk,bng->bkg",soft,standardized)/cells.shape[1]
        soft_conditional=soft_moments/soft_proportion[:,:,None].clip(min=1e-8)
        means=cells.mean(1)
        np.testing.assert_allclose(moments.sum(1),standardized.mean(1),atol=1e-12)
        return {"mean":means,"proportion":proportions,"full":np.column_stack([proportions,moments.reshape(len(cells),-1)]),
                "mean_proportion":np.column_stack([means,proportions]),
                "soft_proportion":soft_proportion,
                "soft_full":np.column_stack([soft_proportion,soft_moments.reshape(len(cells),-1)]),
                "soft_conditional":np.column_stack([soft_proportion,soft_conditional.reshape(len(cells),-1)])}[kind]
    def score(prediction):
        return {str(block):float(np.sqrt(np.mean((prediction[blocks==block]-y[test,2][blocks==block])**2)))
                for block in np.unique(blocks)}
    records=[]
    def add(round_id,arm,prediction,**extra):
        unit=score(prediction)
        records.append(dict(round=round_id,arm=arm,units=unit,macro=float(np.mean(list(unit.values()))),**extra))
    stage=np.broadcast_to(y[train,2].mean(0),(len(test),16))
    models={}
    kinds=("mean","proportion","full","soft_proportion","soft_full","soft_conditional")
    for kind in kinds:
        all_features=[features(x[:,t],kind) for t in range(3)]
        model=ridge(all_features[0][train],y[train,2])
        models[kind]=model
        add(1,kind,model(all_features[0][test]))
        # Shared coarse-state dynamics trained on two actual successive pairs.
        transition=ridge(np.concatenate([all_features[t][train] for t in (0,1)]),
                         np.concatenate([all_features[t+1][train] for t in (0,1)]))
        decoder=ridge(np.concatenate([all_features[t][train] for t in (1,2)]),
                      np.concatenate([y[train,t] for t in (1,2)]))
        middle=transition(all_features[0][test])
        add(2,kind+"_open",decoder(transition(middle)))
        add(2,kind+"_restart",decoder(transition(all_features[1][test])))
    add(1,"stage",stage)
    add(1,"persistence",x[test,0].mean(1))
    for kind in ("mean","mean_proportion","full","soft_proportion","soft_full","soft_conditional"):
        z=features(x[:,0],kind)
        add(3,kind,ridge(z[train],y[train,2])(z[test]))
    z=features(x[:,0],"full")
    rng=np.random.default_rng(832)
    shuffled=z.copy()
    # Permute category association jointly for proportions and their moments,
    # separately for every population, leaving the total first moment unchanged.
    for i in range(len(x)):
        order=rng.permutation(8)
        shuffled[i,:8]=z[i,:8][order]
        shuffled[i,8:]=z[i,8:].reshape(8,16)[order].ravel()
    add(3,"category_permuted",ridge(shuffled[train],y[train,2])(shuffled[test]))
    for budget in (4,8,16):
        for repeat in range(20):
            order=np.random.default_rng(1000+repeat).permutation(16)[:budget]
            for kind in models:
                add(4,kind,models[kind](features(x[test,0][:,order],kind)),budget=budget,resample=repeat)
    for kind in kinds:
        first=features(x[:,0],kind)
        second=features(x[:,1],kind)
        history=np.column_stack([first,second])
        reader=ridge(history[train],y[train,2])
        add(5,kind+"_history",reader(history[test]))
        add(5,kind+"_day1",ridge(second[train],y[train,2])(second[test]))
        pooled=features(np.concatenate([x[:,0],x[:,1]],axis=1),kind)
        add(5,kind+"_pooled",ridge(pooled[train],y[train,2])(pooled[test]))
        permutation=np.arange(len(test))
        for environment in np.unique(data["experiment"][test]):
            rows=np.flatnonzero(data["experiment"][test]==environment)
            permutation[rows]=np.roll(rows,1)
        add(5,kind+"_mismatched_history",reader(np.column_stack([first[test][permutation],second[test]])))
    result=dict(panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),train=len(train),test=len(test),
                features=16,clusters=8,seed=832,records=records,stage_units=score(stage),
                moments_sum_identity_verified=True)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    for r in records:
        if r["round"]!=4:print(r["round"],r["arm"],round(r["macro"],6))
    for budget in (4,8,16):
        for kind in models:
            values=[r["macro"] for r in records if r["round"]==4 and r["budget"]==budget and r["arm"]==kind]
            print(4,budget,kind,round(float(np.mean(values)),6),round(min(values),6),round(max(values),6))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
