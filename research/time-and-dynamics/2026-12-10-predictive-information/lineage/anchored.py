"""Post hoc same-capacity persistence-residual controls and deployable historical residuals."""
import json
import sys
from pathlib import Path

import numpy as np
import measure as m


def anchored_model(x,y,w,alpha,anchor,kind):
    return m.train_head(x,y-anchor,w,(kind,alpha))


def prediction(model,x,anchor):
    z=(x-model["mu"])/model["scale"]
    if model["kernel_mean"].size:
        k=np.exp(-m.cdist(z,model["z"],"sqeuclidean")/z.shape[1])
        kw=model["kernel_mean"];w=model["w"]
        z=k-kw-(k@w)[:,None]+kw@w
    return m.project(anchor+model["target"]+z@model["coef"])


def fit_predict(x,u,target,w,setting,a,b):
    if setting[0]=="persist":
        return b
    model=anchored_model(x,target,w,setting[1],a,setting[0])
    return prediction(model,u,b)


def anchor(d,ids,k):
    return d["obs"][ids,1 if k in ("C","D") else 0]


def run(d,tr,te,out):
    choices=[("persist",0)]+m.GRID
    y=d["obs"][:,2]; wt=m.weights(d["exp"][tr])
    outer=m.cv_splits(d,tr)
    pairs=[m.prepare(d,s,v)[0] for s,v in outer]
    full,tm,pm,_,codes=m.prepare(d,tr,te)
    bp=m.historical_oof(d,tr,choices,fit_predict)
    predictions={};audit={};params={};selected={}
    # B and F always see a start anchor; C and D see a measured middle anchor.
    for k in "BCDF":
        scores=[]
        for setting in choices:
            ix=[];pieces=[]
            for (sub,val),f in zip(outer,pairs):
                x,u=f[k];w=m.weights(d["exp"][sub])
                pieces.append(fit_predict(x,u,y[sub],w,setting,anchor(d,sub,k),anchor(d,val,k)))
                ix.extend(val)
            pp=np.concatenate(pieces)[np.argsort(ix)]
            scores.append(wt@m.mse(pp,y[tr]))
        best=np.argmin(scores);setting=choices[best];selected[k]=setting
        x,u=full[k];ha=anchor(d,tr,k);hb=anchor(d,te,k)
        predictions[k]=fit_predict(x,u,y[tr],wt,setting,ha,hb)
        if setting[0]!="persist":
            model=anchored_model(x,y[tr],wt,setting[1],ha,setting[0])
            params.update({k+name:v for name,v in model.items()})
        if k=="D":
            old=np.load(out/f'experiment_{d["exp"][te[0]]}.npz')
            oi,di=old["owner"],old["donor"]
            u=m.inputs(d,te[oi],"D",pm[oi],codes,te[di])
            swapped=fit_predict(x,u,y[tr],wt,setting,ha,d["obs"][te[di],1])
            el=m.mse(swapped,y[te[oi]])
            matched=np.unique(oi)
            audit["E"]=float(np.mean([el[oi==i].mean() for i in matched]))
            audit["D_matched"]=float(m.mse(predictions[k][matched],y[te[matched]]).mean())
            params.update(swap=swapped,owner=oi,donor=di)
    for label,aa,ab in (("pred",tm-d["obs"][tr,0],pm-d["obs"][te,0]),
                         ("obs",d["obs"][tr,1]-tm,d["obs"][te,1]-pm)):
        co=m.ridge(aa,y[tr]-bp,wt,.15)
        predictions["res_"+label]=m.project(predictions["B"]+m.apply(co,ab))
        for j,v in enumerate(co):
            params[label+"residual"+str(j)]=v
    audit.update({k:float(m.mse(v,y[te]).mean()) for k,v in predictions.items()})
    for k in ("F","D","res_obs","res_pred"):
        r=y[te]-predictions["B"];delta=predictions[k]-predictions["B"]
        audit["geometry_"+k]=[float(np.mean(r*delta)),float(np.mean(delta**2))]
    np.savez_compressed(out/f'anchored_{d["exp"][te[0]]}.npz',**predictions,**params,history_oof=bp,test=te)
    return dict(selected=selected,risks=audit)


if __name__=="__main__":
    d=m.data(m.DATA);out=Path(sys.argv[1])
    s={g:run(d,np.where(d["exp"]!=g)[0],np.where(d["exp"]==g)[0],out) for g in ("6","5","4")}
    (out/"anchored.json").write_text(json.dumps(s,indent=1))
    print(json.dumps({k:{i:round(v["risks"][i],6) for i in ("B","C","D","E","F","res_obs","res_pred")} for k,v in s.items()}))
