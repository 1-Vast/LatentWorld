"""Drug-conditioned shared displacement dynamics with matched cold-drug controls."""
from pathlib import Path
import sys,json,hashlib
import numpy as np


old="/root/autodl-tmp/lcw_cvaction10_20261203.v3IwNK/data.npz"


def prepare(replacement=None):
    d=dict(np.load(old))
    if replacement:
        more=np.load(replacement)
        d["x"],d["y"]=more["vehicle"],more["treated"]
        assert np.array_equal(d["row"],more["row"])
    delta=d["y"]-d["x"]
    i,j=d["pairs"].T
    anc=[]
    for idx in i:
        cond=(d["drug"]==d["drug"][idx])&(d["dose"]==d["dose"][idx])&(d["h"]==24)&(d["rep"]!=d["rep"][idx])
        refs=[]
        for bg in ("K562","MCF7"):
            hit=np.flatnonzero(cond&(d["bg"]==bg))
            assert len(hit)==1
            refs.append(delta[hit[0]])
        anc.append(refs)
    dose=np.log1p(d["dose"][i])[:,None]
    return tuple([d["x"][i],np.concatenate([d["fp"][i]*dose,d["mo"][i]*dose,dose],1),np.array(anc).reshape(len(i),-1),
                  delta[i],delta[j],d["drug"][i],d["dose"][i],d["rep"][i]])


def kernel_parts(x,a,q,u,ref,qr,use_ref):
    def lin(tr,te):
        scale=max(1e-10,(tr*tr).sum(1).mean());return (tr@tr.T)/scale,(te@tr.T)/scale
    aa,ac=lin(a,u)
    if use_ref:
        b,c=lin(ref,qr);aa=(aa+b)/2;ac=(ac+c)/2
    xc=x.mean(0); xx,xq=lin(x-xc,q-xc)
    return aa,ac,aa*(1+xx),ac*(1+xq)


def fit(val,ridge):
    w,U=np.linalg.eigh((val+val.T)*.5)
    return (U/np.maximum(w+ridge,ridge))@U.T


def laws(d,t,v,ref=True,selection=None):
    x,a,probe,m,y,g,dose,rep=d
    ka,qa,K,Q=kernel_parts(x[t],a[t],x[v],a[v],probe[t],probe[v],ref)
    _,_,_,common=kernel_parts(x[t],a[t],np.tile(x[t].mean(0),(len(v),1)),a[v],probe[t],probe[v],ref)
    def allow(name,key):return selection is None or selection.get(name)==key
    for l in (.03,.3,3.):
        coef=fit(K,l)
        cm=coef@m[t];early=Q@cm
        if allow("direct",l):yield ("direct",l),Q@(coef@y[t])
        # A smooth direct kernel and a separate-stage model use the same drug reference profiles.
        bn=np.sqrt(np.maximum(np.diag(ka),1e-12))
        ksim=ka/(bn[:,None]*bn[None,:])
        extra=K+ksim*ka
        # Query self-similarities come from the corresponding probe and molecule vectors.
        acscale=max(1e-10,(a[t]*a[t]).sum(1).mean())
        diag=(a[v]*a[v]).sum(1)/acscale
        if ref:diag=(diag+(probe[v]*probe[v]).sum(1)/max(1e-10,(probe[t]*probe[t]).sum(1).mean()))/2
        qs=qa/(np.sqrt(np.maximum(diag,1e-12))[:,None]*bn[None,:])
        if allow("direct nonlinear",l):yield ("direct nonlinear",l),(Q+qs*qa)@(fit(extra,l)@y[t])
        scale=max(1e-8,np.square(m[t]).sum(1).mean())
        km=m[t]@m[t].T/scale
        if allow("separate",l):
            yield ("separate",l),(Q+qa*(early@m[t].T/scale))@(fit(K+ka*km,l)@y[t])
        for tau in (12.,48.,120.,float("inf")):
            h1,h2=((1.,1.) if not np.isfinite(tau) else (1-np.exp(-24/tau),1-np.exp(-48/tau)))
            hz=np.r_[np.full(len(t),h1),np.full(len(t),h2)]
            # Least squares on the observed transitions, in RNA units; no inverse-step weighting.
            gram=np.block([[K,K],[K,K+ka*km]])*hz[:,None]*hz[None,:]
            co=fit(gram,l)@np.concatenate([m[t],y[t]-(1-h2)*m[t]])
            def push(C,ca,s,h):
                c=np.concatenate([C,C+ca*(s@m[t].T/scale)],axis=1)
                return (1-h)*s+(h*c*hz[None,:])@co
            z=np.zeros_like(m[v]); first=push(Q,qa,z,h1);shared=push(common,qa,z,h1)
            family="unconstrained time" if not np.isfinite(tau) else "shared time"
            key=f"{tau}/{l}"
            if allow(family,key):yield (family,key),push(Q,qa,first,h2)
            if selection and selection.get("shared time")==key:
                yield ("skip",key),push(Q,qa,shared,h2)
                yield ("measured",key),push(Q,qa,m[v],h2)
                yield ("24 h prediction",key),first
                peers=[];legal=[]
                for j,row in enumerate(v):
                    k=np.flatnonzero((g[v]==g[row])&(dose[v]==dose[row])&(rep[v]!=rep[row]))
                    if not len(k):continue
                    peers.append(shared[j:j+1]+first[k]-shared[k]);legal.append((j,len(k)))
                if legal:
                    ids=np.repeat([j for j,n in legal],[n for j,n in legal])
                    zz=push(Q[ids],qa[ids],np.concatenate(peers),h2)
                    out=np.full(len(v),np.nan)
                    for j,n in legal:out[j]=np.sqrt(np.square(zz[ids==j]-y[v[j]]).mean(1)).mean()
                    yield ("swapped errors",key),out


def folds(g):
    ids=sorted(set(g),key=lambda x:hashlib.sha256(("anchor/"+x).encode()).digest())
    e=np.array([ids.index(x)%4 for x in g])
    return [(np.flatnonzero(e!=i),np.flatnonzero(e==i)) for i in range(4)]


def run(d,name):
    x,a,p,m,y,g,dose,rep=d
    by={};units=[];arr={};configs=[]
    def err(z,target):return np.sqrt(np.square(z-target).mean(1))
    for i,(tr,te) in enumerate(folds(g)):
        for ref,tag in ((True,""),(False," no reference")):
            scores={}
            for ix,jx in folds(g[tr]):
                u,v=tr[ix],tr[jx]
                for key,z in laws(d,u,v,ref):
                    e=err(z,y[v]);scores.setdefault(key,[]).extend(e[g[v]==t].mean() for t in set(g[v]))
            best={fam:min([k for f,k in scores if f==fam],key=lambda k:np.mean(scores[fam,k])) for fam,_ in scores}
            configs.append(dict(fold=i,ref=ref,best=best))
            for (fam,k),z in laws(d,tr,te,ref,best):
                e=z if fam=="swapped errors" else err(z,m[te] if fam=="24 h prediction" else y[te])
                by.setdefault(fam+tag,[]).extend(e);arr[f"{i}/{fam}{tag}"]=z
        units.extend(g[te]);arr[f"{i}/drug"]=g[te];arr[f"{i}/truth"]=y[te];arr[f"{i}/mid"]=m[te]
    ids=np.array(units);order=np.unique(ids)
    vals={k:np.array([np.nanmean(np.asarray(v)[ids==u]) if np.isfinite(np.asarray(v)[ids==u]).any() else np.nan for u in order]) for k,v in by.items()}
    rng=np.random.default_rng(741);draw=rng.integers(len(order),size=(5000,len(order)))
    dif={k:np.nanquantile(np.nanmean((vals["shared time"]-v)[draw],axis=1),[.025,.975]).tolist() for k,v in vals.items()}
    out=dict(genes=x.shape[1],drugs=len(order),paths=len(x),matched_swaps=int(np.isfinite(by["swapped errors"]).sum()),scores={k:float(np.nanmean(v)) for k,v in vals.items()},difference=dif,configs=configs)
    Path(name+".json").write_text(json.dumps(out,indent=2));np.savez_compressed(name+"-pred.npz",**arr)
    print(name,out["scores"],flush=True)


if __name__=="__main__":run(prepare(sys.argv[2] if len(sys.argv)>2 else None),sys.argv[1])
