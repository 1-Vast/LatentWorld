"""Cold-drug test of time accumulation along empirical reference-cell dose curves."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np

ACTION=Path("/root/autodl-tmp/lcw_cvaction10_20261203.v3IwNK/data.npz")
RNA=Path("/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/drug/continuation-axis.npz")
LEVEL=np.array([.01,.1,1,10])
RIDGE=(.03,.3,3.)
EXPO=(.5,1.,2.)


def load():
    src=np.load(ACTION);r=np.load(RNA)
    assert np.array_equal(src["row"],r["row"])
    response=r["treated"]-r["vehicle"]
    references={}
    for i,(bg,g,d,h,rep) in enumerate(zip(src["bg"],src["drug"],src["dose"],src["h"],src["rep"])):
        if bg in ("K562","MCF7") and h==24:
            key=(g,d,bg,rep)
            assert key not in references
            references[key]=response[i]
    curve=[];ii=[];jj=[]
    for i,j in src["pairs"]:
        assert src["drug"][i]==src["drug"][j] and src["dose"][i]==src["dose"][j]
        assert src["rep"][i]==src["rep"][j] and src["bg"][i]==src["bg"][j]=="A549"
        assert (src["h"][i],src["h"][j])==(24,72)
        rep="rep1" if src["rep"][i]=="rep2" else "rep2"
        keys=[(src["drug"][i],d,bg,rep) for d in LEVEL for bg in ("K562","MCF7")]
        if not all(k in references for k in keys):continue
        curve.append(np.array([references[k] for k in keys]).reshape(4,-1))
        ii.append(i);jj.append(j)
    ii=np.array(ii);jj=np.array(jj)
    a=np.c_[src["fp"][ii],src["mo"][ii],np.ones(len(ii))]*np.log1p(src["dose"][ii,None])
    return dict(x=r["vehicle"][ii],a=a,curve=np.array(curve),m=response[ii],y=response[jj],
                g=src["drug"][ii],dose=src["dose"][ii],rep=src["rep"][ii],rows=ii,
                vocabulary=len(r["genes"]),before=len(src["pairs"]))


def gram(a):
    a=np.asarray(a,np.float32).reshape(len(a),-1)
    return np.asarray(a@a.T/max(1,a.shape[1]),np.float64)


def features(d):
    n=len(d["g"]); pos=np.searchsorted(LEVEL,d["dose"])
    assert np.array_equal(LEVEL[pos],d["dose"])
    curve=np.concatenate((d["curve"],d["curve"][:,[1,2,3,0]]))
    rows=np.arange(2*n);idx=np.tile(pos,2)
    at=curve[rows,idx]
    low=curve[rows,np.maximum(idx-1,0)]-at
    high=curve[rows,np.minimum(idx+1,3)]-at
    o={"x":gram(d["x"]),"chem":gram(d["a"]),"full":gram(curve),"at":gram(at),
       "slope":gram(np.concatenate((low,high),1)),"m":gram(d["m"])}
    for k in (0.,*EXPO):
        new=np.minimum(3.,idx+k*np.log10(3))
        lower=new.astype(int);w=(new-lower)[:,None]
        effective=(1-w)*curve[rows,lower]+w*curve[rows,np.minimum(lower+1,3)]
        o[k]=gram(effective)
    return o


def kernel(mat,t,v,kind,center=False):
    sub=mat[np.ix_(t,t)];cross=mat[np.ix_(v,t)]
    ds=np.diag(mat)[v]
    if center:
        a=sub.mean(0);b=cross.mean(1);m=a.mean()
        sub=sub-a-a[:,None]+m
        cross=cross-b[:,None]-a+m
        ds=ds-2*b+m
    sc=max(1e-10,np.diag(sub).mean())
    if kind=="rbf":
        return (np.exp(-np.maximum(np.diag(sub)[:,None]+np.diag(sub)-2*sub,0)/(2*sc)),
                np.exp(-np.maximum(ds[:,None]+np.diag(sub)-2*cross,0)/(2*sc)))
    return sub/sc,cross/sc


def weights(k,r):
    w,u=np.linalg.eigh((k+k.T)*.5)
    return (u/np.maximum(w+r,r))@u.T


def core(d,b,t,v,variant="own"):
    n=len(d["g"]); vr=v.copy()
    if variant=="dose-swap":vr+=n
    if variant=="wrong-drug":
        for j,i in enumerate(v):
            possible=v[(d["g"][v]!=d["g"][i])&(d["rep"][v]==d["rep"][i])&(d["dose"][v]==d["dose"][i])]
            assert len(possible)
            items=sorted(possible,key=lambda a:hashlib.sha256((str(i)+"|"+str(a)).encode()).digest())
            vr[j]=items[0]
    x,xx=kernel(b["x"],t,v,"linear",True)
    # The two stages see the same chemistry, entire reference curve and nominal dose.
    # Only the late stage can substitute an explicitly accumulated effective response.
    def action(kind,mode,k=0.):
        cc=kernel(b["chem"],t,v,kind)
        qq=kernel(b["at" if mode!="effective" else k],t,vr,kind)
        ff=kernel(b["full"],t,vr,kind);ss=kernel(b["slope"],t,vr,kind)
        if mode=="nominal":return tuple((a+q)/2 for a,q in zip(cc,qq))
        return tuple((a+2*q+f+s)/5 for a,q,f,s in zip(cc,qq,ff,ss))
    def origin(ar):
        k,q=ar
        return k*(1+.3*x),q*(1+.3*xx)
    k,q=action("linear","full");ke,qe=origin((k,q))
    mk=b["m"][np.ix_(t,t)];scale=max(1e-10,np.diag(mk).mean());mk/=scale
    early={}
    for lam in RIDGE:
        co=weights(ke,lam)@d["m"][t]
        early[lam]=(qe@co,q@co)
    return action,origin,early,mk,scale


def predict(d,b,t,v,variant="own",chosen=None):
    action,origin,early,mk,scale=core(d,b,t,v,variant)
    m,y=d["m"][t],d["y"][t]
    g=d["g"];dose=d["dose"];rep=d["rep"]
    def wanted(name,conf):
        return chosen is None or chosen.get(name)==conf
    for mode in ("nominal","full"):
        lin=origin(action("linear",mode));rbf=origin(action("rbf",mode))
        # RBF alone, linear alone, or an equal mixture. Three options per ridge,
        # matching the candidate's three exposure factors per ridge.
        for blend in (0.,.5,1.):
            k,q=[(1-blend)*a+blend*w for a,w in zip(lin,rbf)]
            for lam in RIDGE:
                conf=(lam,blend);name="direct "+mode
                if wanted(name,conf):
                    yield name,conf,q@(weights(k,lam)@y)
    for family,exponents in [("exposure",EXPO),("no accumulation",(0.,)),("separate",(.0,))]:
        for expo in exponents:
            a,aq=action("linear","effective",expo)
            k,q=origin((a,aq))
            for lam in RIDGE:
                conf=(lam,expo)
                if not wanted(family,conf):continue
                first,shared=early[lam]
                # Gain fixed to unity for the mechanistic residual, independently fitted
                # 72h conditional map for the untied two-stage comparator.
                gain=0. if family=="separate" else 1.
                coef=weights(k+a*mk,lam)@(y-gain*m)
                def push(state,indices=None):
                    zq=q if indices is None else q[indices]
                    za=aq if indices is None else aq[indices]
                    return gain*state + (zq+za*(state@m.T/(m.shape[1]*scale)))@coef
                yield family,conf,push(first)
                if chosen is not None and family=="exposure" and variant=="own":
                    yield "measured",conf,push(d["m"][v])
                    yield "skip source update",conf,push(shared)
                    yield "without first displacement",conf,push(np.zeros_like(first))
                    wrong=[];evaluated=[]
                    for i,u in enumerate(v):
                        candidates=np.flatnonzero((g[v]==g[u])&(dose[v]==dose[u])&(rep[v]!=rep[u]))
                        if len(candidates)!=1:continue
                        wrong.append(shared[i]+first[candidates[0]]-shared[candidates[0]])
                        evaluated.append(i)
                    z=np.full(first.shape,np.nan)
                    if wrong:z[evaluated]=push(np.array(wrong),np.array(evaluated))
                    yield "swapped displacement",conf,z


def folds(groups):
    un=sorted(set(groups),key=lambda v:hashlib.sha256(("anchor/"+v).encode()).digest())
    idx=np.array([un.index(i)%4 for i in groups])
    return [(np.flatnonzero(idx!=k),np.flatnonzero(idx==k)) for k in range(4)]


def err(pred,y):
    return np.sqrt(np.square(pred-y).mean(1))


def run():
    d=load();b=features(d);groups=d["g"];units=np.unique(groups)
    families=defaultdict(list);arr={};ids=[];sel=[]
    for f,(tr,te) in enumerate(folds(groups)):
        val=defaultdict(list)
        for it,iv in folds(groups[tr]):
            t,v=tr[it],tr[iv]
            for meth,conf,z in predict(d,b,t,v):
                loss=err(z,d["y"][v])
                val[meth,conf].extend(loss[groups[v]==u].mean() for u in np.unique(groups[v]))
        best={meth:min([c for name,c in val if name==meth],key=lambda c:np.mean(val[meth,c]))
              for meth,_ in val};sel.append(best)
        for alt in ("own","wrong-drug","dose-swap"):
            chosen=best if alt=="own" else {"exposure":best["exposure"]}
            for meth,c,z in predict(d,b,tr,te,alt,chosen):
                name=meth if alt=="own" else alt
                families[name].extend(err(z,d["y"][te]));arr[f"{f}/{name}"]=z.astype(np.float32)
        arr[f"{f}/truth"]=d["y"][te];arr[f"{f}/test"]=d["rows"][te];ids.extend(groups[te])
        print("finished fold",f,best,flush=True)
    ids=np.array(ids);values={k:np.asarray(v) for k,v in families.items()}
    rng=np.random.default_rng(8712);boot=rng.integers(len(units),size=(5000,len(units)))
    def perdrug(e,mask):
        return np.array([np.mean(e[(ids==g)&mask]) if np.any((ids==g)&mask) else np.nan for g in units])
    out={}
    for k,e in values.items():
        ok=np.isfinite(e);valid=perdrug(e,ok)
        delta=perdrug(values["exposure"]-e,ok)
        out[k]=dict(rmse=float(np.nanmean(valid)),legal=int(ok.sum()),drugs=int(np.isfinite(valid).sum()),
                    exposure_on_same=float(np.nanmean(perdrug(values["exposure"],ok))),
                    mean_difference=float(np.nanmean(delta)),wins=int((delta<0).sum()),
                    conditional_interval=np.nanquantile(np.nanmean(delta[boot],1),[.025,.975]).tolist())
    np.savez_compressed("predictions.npz",drug=ids,**arr)
    Path("scores.json").write_text(json.dumps(dict(before=d["before"],paths=len(ids),drugs=len(units),
        genes=d["vocabulary"],folds=sel,scores=out,drug_names=units.tolist()),indent=2))


if __name__=="__main__":run()
