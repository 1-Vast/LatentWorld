"""A shared path law with unchanged one-time marginal means and covariances."""
import json
from pathlib import Path
import numpy as np

from forecast import rows_by_origin,kpred,avg


def moments(q):
    return np.column_stack([q[:,:,3],q[:,:,5]-q[:,:,1]])


def margin(x,y,tr,te,cfg=None):
    if cfg=="common":return y[tr].mean(0,keepdims=True)+np.zeros_like(y[te])
    p = kpred(x,y,tr,te,cfg)
    if cfg is None:
        out=dict(p)
        out["common"]=margin(x,y,tr,te,"common")
        return out
    return next(p)[1]


def white(residual,w):
    mu=w@residual
    centered=residual-mu
    cov=(centered.T*w)@centered
    cov=.65*cov+.35*np.diag(np.diag(cov))+.001*np.eye(cov.shape[0])
    e,u=np.linalg.eigh(cov)
    return mu,(u/e**.5)@u.T,(u*e**.5)@u.T,float(np.log(e).sum())


def cap(mat,ceiling=.9):
    u,s,v=np.linalg.svd(mat,full_matrices=False)
    return (u*np.minimum(s,ceiling))@v


def normalized(v):
    return v/max(1e-9,np.linalg.norm(v))


def family_models(x,z,w,t1,t2):
    d=x.shape[1]
    C=(x.T*w)@z
    eye=np.eye(d)
    yield "independent","none",np.zeros_like(C)
    scalar=eye*np.clip(np.trace(C)/d,0,.9)
    diag=np.diag(np.clip(np.diag(C),0,.9))
    h1=normalized(t1)
    h2=normalized(t2)
    yield "static common", "scalar",scalar
    for s in (0,.25,.5,.75,1.):
        yield "static components", str(s),scalar+s*(diag-scalar)
    for strength in (0,.15,.35,.65,.9):
        for pos in (0,.5,1):
            baseline=pos*diag+(1-pos)*scalar
            yield "direct joint",f"{strength}/{pos}",cap(baseline*(1-strength)+strength*C)
        for rank in (1,3,6,12):
            u,e,v=np.linalg.svd(C,full_matrices=False)
            low=(u[:,:rank]*e[:rank])@v[:rank]
            yield "static variable loadings",f"{strength}/{rank}",cap((1-strength)*scalar+strength*low)
    for pos in (0,.5,1.):
        baseline=pos*diag+(1-pos)*scalar
        direction=np.outer(h1,h2)
        impulse=float(h1@(C-baseline)@h2)
        for shrink in (.25,.6,1.):
            for shared in (0,.15):
                r=baseline+direction*impulse*shrink
                yield "phase propagation",f"{pos}/{shrink}/{shared}",cap((1-shared)*r+shared*C)


def score(r,x,z,truth,mean,color,det,returnpoint=False):
    cov=np.eye(r.shape[0])-r.T@r
    e,u=np.linalg.eigh(cov)
    residual=z-x@r
    q=((residual@u)**2/e).sum(1)
    d=x.shape[1]
    nll=.5*(q+np.log(e).sum()+det+(x*x).sum(1)+2*d*np.log(2*np.pi))/(2*d)
    y=mean+x@r@color
    rmse=((y-truth)**2).mean(1)
    return (nll,rmse,y) if returnpoint else (nll,rmse)


def group_weights(groups):
    return np.array([1./(len(set(groups))*np.count_nonzero(groups==g)) for g in groups])


def permute(x,groups):
    output=x.copy()
    for g in np.unique(groups):
        rows=np.where(groups==g)[0]
        if len(rows)>1:output[rows]=x[np.roll(rows,1)]
    return output


def run(name):
    d=np.load(name+"-features.npz")
    m=moments(d["q"])
    data={};full={};sets=[]
    for days,rows in rows_by_origin(d):
        a,b,c=rows.T
        groups=d["group"][a];donor=d["donor"][a];split=d["split"][a]
        tr,va,te=[np.flatnonzero(split==s) for s in ("train","val","test")]
        if not len(va) or not len(te):continue
        views=[d["mean"][a],d["q"][a]]
        OOF=[];scores_mu=[];params=[]
        for y in (m[b],m[c]):
            cand=margin(views,y,tr,va)
            best=min(cand,key=lambda k:avg(((cand[k]-y[va])**2).mean(1),groups[va]))
            params.append(best)
            scores_mu.append(margin(views,y,tr,np.r_[va,te],best))
            estimate=np.empty((len(groups),y.shape[1]))
            for g in np.unique(groups[tr]):
                held=tr[groups[tr]==g]
                train=tr[(groups[tr]!=g)&(~np.isin(donor[tr],donor[held]))]
                estimate[held]=margin(views,y,train,held,best)
            OOF.append(y[tr]-estimate[tr])
        w=group_weights(groups[tr])
        Q=[white(x,w) for x in OOF]
        train1,train2=[(x-q[0])@q[1] for x,q in zip(OOF,Q)]
        mu1,mu2=[p+q[0] for p,q in zip(scores_mu,Q)]
        t=np.r_[va,te]
        x=(m[b[t]]-mu1)@Q[0][1];z=(m[c[t]]-mu2)@Q[1][1]
        # The two tangents are learned from the measured training path alone.
        t1=(w@(m[b[tr]]-m[a[tr]]))@Q[0][1]
        t2=(w@(m[c[tr]]-m[b[tr]]))@Q[1][1]
        models={(f,k):r for f,k,r in family_models(train1,train2,w,t1,t2)}
        vals={k:score(r,x[:len(va)],z[:len(va)],m[c[va]],mu2[:len(va)],Q[1][2],Q[0][3]+Q[1][3])[0] for k,r in models.items()}
        selected={f:min([k for fam,k in models if fam==f],key=lambda k:avg(vals[f,k],groups[va])) for f,k in models}
        state={f:models[f,k] for f,k in selected.items()}
        xt,zt=x[len(va):],z[len(va):]
        # Static covariance is observationally equivalent for an unrestricted
        # pair of time-dependent readouts of one shared Gaussian variable.
        mv={}
        for f,r in state.items():
            ll,loss,yh=score(r,xt,zt,m[c[te]],mu2[len(va):],Q[1][2],Q[0][3]+Q[1][3],True)
            mv["NLL "+f]=ll;mv["MSE "+f]=loss
            full[f"{days[0]}/{f}/R"]=r
            full[f"{days[0]}/{f}/conditional"]=yh
            if f=="phase propagation":
                xx=permute(xt,groups[te])
                wrong,swm=score(r,xx,zt,m[c[te]],mu2[len(va):],Q[1][2],Q[0][3]+Q[1][3])
                mv["NLL swapped"]=wrong;mv["MSE swapped"]=swm
        for k,v in mv.items():full[f"{days[0]}/score/{k}"]=v
        tag=str(days[0]);full.update({tag+"/"+k:v for k,v in {"x":xt,"z":zt,"ids":d["ids"][a[te]],"group":groups[te],"mu1":mu1[len(va):],"mu2":mu2[len(va):],"truth1":m[b[te]],"truth2":m[c[te]],"color1":Q[0][2],"color2":Q[1][2]}.items()})
        data[str(days)]={"means":params,"models":selected}
        sets.extend([(g,{k:float(v[j]) for k,v in mv.items()}) for j,g in enumerate(groups[te])])
    scores={}
    for g,row in sets:
        for k,value in row.items():
            scores.setdefault(k,{}).setdefault(str(g),[]).append(value)
    result={"selection":data,"scores":{k:float(np.mean([np.mean(v) for v in a.values()])) for k,a in scores.items()},
            "cultures":{k:{g:float(np.mean(v)) for g,v in a.items()} for k,a in scores.items()}}
    Path(name+"-paths.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(name+"-paths.npz",**full)
    print(name,result["scores"],flush=True)


if __name__=="__main__":
    for panel in ("Cuomo","Jerber"):run(panel)
