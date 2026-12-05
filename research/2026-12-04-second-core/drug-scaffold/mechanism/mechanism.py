"""One predeclared decomposition of a new-compound reporter state into common activity and an orthogonal direction."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from screen import choice,ridge
from gdsc import load_data
from panel import BASE

def rbf(a,b):
    d=a.shape[1];ra=(a*a).sum(1)/d;rb=(b*b).sum(1)/d
    return np.maximum(0,ra[:,None]+ra-2*a@a.T/d),np.maximum(0,rb[:,None]+ra-2*b@a.T/d)

def balanced(a,b):
    mean=a.mean(0);scale=np.maximum(.01,a.std(0))
    return (a-mean)/scale,(b-mean)/scale

def evaluate(pack,yt,fit,dev,reps=(None,None),include_trees=True,swaps=False):
    raw=pack["rna"];ss=pack["cycle"]
    def values(x,ids,split):
        return x[ids].mean(1) if split is None else x[ids,split]
    a=values(raw,fit,reps[0]);b=values(raw,dev,reps[1]);ca=values(ss,fit,reps[0]);cb=values(ss,dev,reps[1])
    # Baseline scales come only from training drugs. Project around the carrier, so zero means zero perturbation.
    scale=np.maximum(a.std(0),.04);A=a/scale;B=b/scale
    M=A-A.mean(0);y=yt[fit];yc=y-y.mean()
    rows=M@M.T/M.shape[1]
    outcomes=np.column_stack([yc,ca[:,:2]-ca[:,:2].mean(0)])
    axes=M.T@np.linalg.solve(rows+1.*np.eye(len(rows)),outcomes)
    U=np.linalg.qr(axes,mode="reduced")[0]
    aa=A@U;bb=B@U;ar=A-aa@U.T;br=B-bb@U.T
    an=np.linalg.norm(ar,axis=1);bn=np.linalg.norm(br,axis=1)
    ua=ar/np.maximum(an[:,None],1e-12);ub=br/np.maximum(bn[:,None],1e-12)
    amp=np.column_stack([aa,an,np.linalg.norm(A,axis=1),np.linalg.norm(a,axis=1),ca])
    bamp=np.column_stack([bb,bn,np.linalg.norm(B,axis=1),np.linalg.norm(b,axis=1),cb])
    u,v=balanced(amp,bamp);da,db=rbf(u,v);ka,va=np.exp(-da/2),np.exp(-db/2)
    kr=np.exp(-np.maximum(0,1-ua@ua.T));vr=np.exp(-np.maximum(0,1-ub@ua.T))
    out=defaultdict(dict)
    for method,train,test in (("raw KRR",A,B),("64-gene raw KRR",A[:,pack["small"]],B[:,pack["small"]]),
                              ("cell-cycle",ca,cb),("activity only",amp,bamp)):
        ta,tb=balanced(train,test);sa,sb=rbf(ta,tb)
        for width in (.5,2.):
            K=np.exp(-sa/width);V=np.exp(-sb/width)
            for lam in (.1,1.,8.,32.):
                out[method][width,lam]=ridge(K,V,y,lam)
    out["cycle only directional"]["fixed"]=cb[:,:2].mean(1)
    for weight in (.25,1.):
        K=(ka+weight*kr)/(1+weight)
        for lam in (.1,1.,8.,32.):
            def read(v):return ridge(K,(va+weight*v)/(1+weight),y,lam)
            out["activity and residual direction"][weight,lam]=read(vr)
            if swaps:
                out["activity and residual direction swap"][weight,lam]=np.stack([read(np.roll(vr,s,axis=0)) for s in range(1,len(dev))])
    if include_trees:
        for leaf in (1,4):
            for fract in (.1,.7):
                for label,train,test in ((64,A[:,pack["small"]],B[:,pack["small"]]),(2047,A,B)):
                    tree=ExtraTreesRegressor(n_estimators=48,max_features=fract,min_samples_leaf=leaf,n_jobs=1,random_state=383)
                    tree.fit(train,y);out["raw extra trees"][leaf,fract,label]=tree.predict(test)
    checks=dict(projection_max=float(np.max(abs(ar@U))),reconstruction_max=float(np.max(abs(ar+aa@U.T-A))),
        swapped_squared_length_error=float(np.max(np.abs(np.sum((bb@U.T+np.roll(ub,1,axis=0)*bn[:,None])**2,axis=1)-np.sum(B**2,axis=1)))))
    return out,checks

def chooser(p,y,ids,with_trees):
    obj=defaultdict(lambda:defaultdict(list));fold=p["fold"]
    for f in np.unique(fold[ids]):
        fit=ids[fold[ids]!=f];dev=ids[fold[ids]==f]
        o,_=evaluate(p,y,fit,dev,include_trees=with_trees)
        for method,candidates in o.items():
            for key,pred in candidates.items():
                score=choice(y[dev],pred);obj[method][key].append(score[[0,1,3]])
    return {method:min(vals,key=lambda s:tuple(np.mean(vals[s],axis=0))) for method,vals in obj.items()}

def records(outs):
    return {k:dict(menus=len(v),mean=np.mean(list(v.values()),axis=0).tolist(),per_menu={s:a.tolist() for s,a in v.items()}) for k,v in outs.items()}

def main():
    q=dict(np.load("reporters.npz"));d=dict(np.load("../screen.npz"))
    lab=np.load(BASE/"panel.npz");q["small"]=np.isin(q["symbol"],lab["symbols"]);assert q["small"].sum()==64
    xs=np.unique(d["cell"]);ix=np.array([[np.flatnonzero((d["cell"]==c)&(d["drug"]==k))[0] for k in q["drug"]] for c in xs])
    yy=d["y"][ix];q["fold"]=d["fold"][ix[0]];q["scaffold"]=d["scaffold"][ix[0]];fold=q["fold"]
    output=defaultdict(dict);arc={};diagn=[];selection={};checks={}
    for ci,c in enumerate(xs):
        train_y=yy[1-ci]
        for f in np.unique(fold):
            key=c+"/"+str(f);fit=np.flatnonzero(fold!=f);te=np.flatnonzero(fold==f)
            select=chooser(q,train_y,fit,True);o,ds=evaluate(q,train_y,fit,te,swaps=True);diagn.append(ds)
            selection[key]={m:str(z) for m,z in select.items()}
            gold=yy[ci,te];arc[key+"/index"]=te;arc[key+"/gold"]=gold
            for method,param in select.items():
                pred=o[method][param];output[method][key]=choice(gold,pred);arc[key+"/"+method]=pred
            pp=select["activity and residual direction"];sh=o["activity and residual direction swap"][pp]
            output["amplitude fixed direction swapped"][key]=np.mean([choice(gold,s) for s in sh],axis=0);arc[key+"/swaps"]=sh
            output["one other target viability"][key]=choice(gold,train_y[te]);arc[key+"/other viability"]=train_y[te]
            # Refold the biological effect across independent RNA-well replicates, keeping the primary fitted choices.
            for a,b in ((0,1),(1,0)):
                bank,_=evaluate(q,train_y,fit,te,(a,b),False,True)
                for m in ("activity only","activity and residual direction","raw KRR","64-gene raw KRR","cell-cycle"):
                    k=m+" "+str(a+1)+"→"+str(b+1);pred=bank[m][select[m]];output[k][key]=choice(gold,pred);arc[key+"/"+k]=pred
            # A false per-drug held endpoint and a false unobserved target-state measurement never enter the fitted branch.
            checks[key]=dict(train_scaffolds=len(np.unique(q["scaffold"][fit])),test_drugs=len(te),test_scaffolds=len(set(q["scaffold"][te])),
                overlap=len(set(q["scaffold"][fit])&set(q["scaffold"][te])))
    gd=load_data();common=set(q["drug"])&set(gd["chem"]);assert len(common)==17
    ext=np.flatnonzero(np.isin(q["drug"],list(common)));ban=set(q["scaffold"][ext]);fit=np.flatnonzero(~np.isin(q["scaffold"],list(ban)))
    yt=np.mean(yy,axis=0);params=chooser(q,yt,fit,True);bank,ds=evaluate(q,yt,fit,ext,swaps=True)
    gid=np.array([np.flatnonzero(gd["chem"]==q["drug"][i])[0] for i in ext])
    raw=gd["y"][np.ix_(gd["test"],gid)]
    from functional_reference import pick_line
    ref=pick_line(gd["y"],gd["train"],np.flatnonzero(~np.isin(gd["sf"],list(ban))))[0]
    control=gd["y"][ref,gid];extern=defaultdict(dict);ap={}
    for m,v in params.items():ap[m]=bank[m][v]
    sh=bank["activity and residual direction swap"][params["activity and residual direction"]]
    def external_score(y,s):
        chosen=np.argsort(np.round(s,12),kind="stable")[:3];obs=y[chosen]
        return np.array([obs.min()-y.min(),obs.mean(),y[chosen[0]]-y.min()])
    for c,gt in zip(gd["ids"][gd["test"]],raw):
        use=np.isfinite(gt)
        if use.sum()<3:continue
        for m,pr in ap.items():extern[m][c]=external_score(gt[use],pr[use])
        extern["amplitude fixed direction swapped"][c]=np.mean([external_score(gt[use],s[use]) for s in sh],axis=0)
        if np.sum(use&np.isfinite(control))>=3:
            native=use&np.isfinite(control)
            extern["one other target viability, measured subset"][c]=external_score(gt[native],control[native])
            extern["direction on functional probe measured subset"][c]=external_score(gt[native],ap["activity and residual direction"][native])
    for m,pr in ap.items():arc["GDSC/"+m]=pr
    arc["GDSC/keys"]=q["drug"][ext];arc["GDSC/gold"]=raw;arc["GDSC/swap"]=sh;arc["GDSC/ref"]=control;arc["GDSC/ids"]=gd["ids"][gd["test"]]
    out=dict(primary=records(output),external=records(extern),external_setup=dict(source_training_drugs=len(fit),common=len(ext),
            unavailable_functional_reference=int(np.sum(~np.isfinite(control))),ref_id=gd["ids"][ref],held_backgrounds=len(gd["test"])),
        selections=selection,fold_integrity=checks,maximum_checks={k:max(z[k] for z in [*diagn,ds]) for k in ds})
    Path("mechanism-results.json").write_text(json.dumps(out,indent=2));np.savez_compressed("mechanism-predictions.npz",**arc)
    print({m:round(v["mean"][0],4) for m,v in out["primary"].items() if "→" not in m},flush=True)
    print({m:round(v["mean"][0],4) for m,v in out["external"].items()},flush=True)

if __name__=="__main__":main()
