"""Propagate the observable part of the midpoint along the two evolving mono-drug axes."""
import json
from pathlib import Path
import numpy as np
import combinations as c


def cutoff(D,mode):
    if mode=="parallel library":return D
    out=dict(D)
    for k,v in D.items():
        if len(k[1])!=1:continue
        a=v.copy()
        # Bounded constant-velocity extrapolation: at most one previous window's
        # displacement, no use of the 24 h single-agent outcome.
        a[-1]=a[-2]+(a[-2]-a[-3]) if mode=="12h cutoff" else a[-2]
        out[k]=a
    return out


def midpoint(D,k,training):
    # Early-combination predictor learned from source interactions only.
    x=[];y=[]
    for j in training:
        b,f=c.inputs(D,j)
        x.append(f[-2]); y.append(D[j][-2]-b[-2])
    beta=c.ridge(x,y,.1)
    return c.inputs(D,k)[1][-2]@beta


def parts(D,k,e,rotate):
    line,drug=k
    a=np.stack([D[line,s][-2] for s in drug],axis=1)
    b=np.stack([D[line,s][-1] for s in drug],axis=1)
    gram=a.T@a
    regular=max(np.trace(gram)*.02,1.e-8)
    alpha=np.linalg.solve(gram+regular*np.eye(len(drug)),a.T@e)
    return np.stack([(b if rotate else a)@alpha,e-a@alpha],axis=-1)


def model(D,tr,key,observed,rotate):
    design=[];targets=[]
    for k in tr:
        base,_=c.inputs(D,k)
        e=D[k][-2]-base[-2] if observed else midpoint(D,k,[j for j in tr if j!=k])
        design.append(parts(D,k,e,rotate));targets.append(D[k][-1]-base[-1])
    coef=c.ridge(design,targets,.1)
    b,_=c.inputs(D,key)
    own=D[key][-2]-b[-2] if observed else midpoint(D,key,tr)
    return b[-1]+parts(D,key,own,rotate)@coef,coef,own


def one(D,tr,k):
    b,_=c.inputs(D,k)
    p={"sum":b[-1]}
    params={}
    for mode,observed in (("predicted",False),("observed",True)):
        for name,rotate in (("transport",True),("frozen",False)):
            y,coef,e=model(D,tr,k,observed,rotate)
            p[f"{mode} {name}"]=y
            params[f"{mode} {name}"]=coef
        p[mode+" carry"]=b[-1]+e
    for m in ("direct","direct restart"):
        pars=c.fit(m,D,tr,12.,.1)
        p[m]=c.predict(m,D,k,12.,pars)[0];params[m]=pars
    return p,params


def run():
    D,genes,_=c.load()
    keys=[(line,p) for line in c.LINES for p in c.PAIRS]
    result={};arr={};weights={}
    for mode in ("parallel library","12h cutoff","12h hold"):
        x=cutoff(D,mode)
        result[mode]={}
        for axis,scheme in ((0,"line"),(1,"pair")):
            scores={}
            for k in keys:
                tr=[j for j in keys if j[axis]!=k[axis]]
                te=[j for j in keys if j[axis]==k[axis] and j!=k]
                p,params=one(x,tr,k);b,_=c.inputs(x,k)
                tag=mode+"/"+scheme+"/"+":".join(k)
                for m,observed in (("predicted",False),("observed",True)):
                    zs=[]
                    for t in te:
                        bt,_=c.inputs(x,t)
                        e=x[t][-2]-bt[-2] if observed else midpoint(x,t,tr)
                        zs.append(b[-1]+parts(x,k,e,True)@params[m+" transport"])
                    arr[tag+"/"+m+" swapped"]=np.stack(zs)
                    scores.setdefault(m+" swapped",[]).append(np.mean([c.rmse(z-D[k][-1]) for z in zs]))
                for m,z in p.items():
                    arr[tag+"/"+m]=z
                    scores.setdefault(m,[]).append(c.rmse(z-D[k][-1]))
                for m,z in params.items():weights[tag+"/"+m]=z
            result[mode][scheme]={m:dict(mean=np.mean(v),by_condition=dict(zip([":".join(k) for k in keys],v))) for m,v in scores.items()}
    Path("transport.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed("transport-weights.npz",**weights)
    np.savez_compressed("transport-predictions.npz",**arr)
    print({mode:{s:{m:round(a["mean"],4) for m,a in tab.items()} for s,tab in schemes.items()} for mode,schemes in result.items()})


if __name__=="__main__":run()
