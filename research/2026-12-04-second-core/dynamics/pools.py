"""Source pools and optional sentinel measurements; all methods see the same cells."""
import json
from pathlib import Path
import numpy as np
import experiment as ex


def pool(x,groups):
    return np.stack([x[groups==g].mean(0) for g in groups])


class Regression:
    """Gene-wise regression, shrunk toward coefficient sharing across similar genes."""
    def __init__(self,x,y,groups,lam,mix):
        n=len(x)
        u,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
        w=1/(len(u)*counts[inv])
        self.mx=np.einsum('n,ngk->gk',w,x)
        self.my=np.einsum('n,ngk->gk',w,y)
        self.s=np.sqrt(np.maximum(np.einsum('n,ngk->gk',w,(x-self.mx)**2),.015**2))
        sy=np.sqrt(np.maximum(np.einsum('n,ngk->gk',w,(y-self.my)**2),.015**2))
        x=(x-self.mx)/self.s
        y=(y-self.my)/sy
        cov=np.einsum('n,ngi,ngj->gij',w,x,x)
        cross=np.einsum('n,ngi,ngj->gij',w,x,y)
        labels=np.argsort(np.argsort(self.my[:,0],kind='stable'),kind='stable')*8//len(sy)
        for k in range(8):
            sel=labels==k
            for a in (cov,cross):
                a[sel] = (1-mix)*a[sel]+mix*a[sel].mean(0)
        self.coef=np.linalg.solve(cov+lam*np.eye(x.shape[2]),cross)*sy[:,None,:]

    def pred(self,x):
        return self.my+np.einsum('ngi,gik->ngk',(x-self.mx)/self.s,self.coef)


def levels(x,g):
    common=pool(x,g)
    return np.concatenate((common,x-common),axis=2)


def pairs(groups,donor):
    i,j=np.where((groups[:,None]==groups[None,:])&(donor[:,None]!=donor[None,:]))
    return i,j


def prepare(study,role):
    x,_,meta,times,spl=ex.data(study)
    jobs=[]
    for h in range(len(times)-2):
        tr=spl([h,h+1,h+2],'train')
        te=spl([h,h+1,h+2],role)
        parts=[]
        for rows in (tr,te):
            g=meta[rows[:,0],2]; d=meta[rows[:,0],3]
            i,j=pairs(g,d)
            x0=x[rows[:,0]];m=x[rows[:,1]];y=x[rows[:,2]];lv=levels(x0,g)
            direct=np.concatenate((lv[i],x0[j],m[j]),axis=2)
            parts.append((x0,m,y,g,i,j,lv,direct))
        jobs.append(parts)
    return jobs


def kfit(train,valid,y,gr,lam,kind):
    xx=train.reshape(len(train),-1)
    mm=xx.mean(0);sd=np.maximum(xx.std(0),.015)
    xx=(xx-mm)/sd
    vv=(valid.reshape(len(valid),-1)-mm)/sd
    def kernel(a,b):
        k=a@b.T/xx.shape[1]
        if kind=='rbf':
            v1=(a*a).mean(1);v2=(b*b).mean(1)
            return np.exp(-(v1[:,None]+v2-2*k)/2)
        return k
    kk=kernel(xx,xx);kv=kernel(vv,xx)
    u,ii,cnt=np.unique(gr,return_inverse=True,return_counts=True)
    w=len(xx)/(len(u)*cnt[ii]); wn=w/w.sum()
    v=wn@y.reshape(len(y),-1)
    kv=kv-(kv@wn)[:,None]-(wn@kk)[None,:]+wn@kk@wn
    kk=kk-(kk@wn)[:,None]-(wn@kk)[None,:]+wn@kk@wn
    alpha=np.linalg.solve(kk+np.diag(lam/w),y.reshape(len(y),-1)-v)
    return (kv@alpha+v).reshape(len(vv),*y.shape[1:])


def model(train,test,method,params):
    x,m,y,g,i,j,lv,full=train
    v,me,yt,h,oi,oj,lve,testfull=test
    if method.endswith('kernel'):
        kind,lam=params
        inp,iv,tgt,grp=(lv,lve,y,g) if method.startswith('open') else (full,testfull,y[i],g[i])
        return kfit(inp,iv,tgt,grp,lam,kind)
    lam,mix,gain=params
    if method=='observable direct':
        return Regression(full,y[i],g[i],lam,mix).pred(testfull)
    if method=='open pool direct':
        return Regression(lv,y,g,lam,mix).pred(lve)
    first=Regression(lv,m,g,lam,mix)
    second=Regression(levels(m,g),y,g,lam,mix)
    predicted=first.pred(lve)
    if method=='open pool two':return second.pred(levels(predicted,h))
    if method=='open pool skip':return second.pred(levels(first.my+v-first.mx[:,:2],h))
    if method=='true own restart':return second.pred(levels(me,h))
    # Independently measured innovation of one sentinel from the training pool.
    oof=np.empty_like(m)
    for group in np.unique(g):
        a=g!=group;b=~a
        oof[b]=Regression(lv[a],m[a],g[a],lam,mix).pred(lv[b])
    err=m-oof
    correction=Regression(err[j],err[i],g[i],lam,mix)
    residual=me[oj]-predicted[oj]
    if method=='sentinel transferred':
        shared=gain*correction.pred(residual)
    else:
        shared=gain*residual
    pre=levels(predicted,h)[oi].copy()
    # Infer a shared environmental update. Target-specific residual stays unchanged.
    pre[:,:,:2]+=shared
    return second.pred(pre)


def configs(method):
    if method.endswith('kernel'):
        return [(k,l) for k in ('rbf','linear') for l in (.05,.3,1.5,8)]
    gains=(.2,.55,1.,1.5) if method.startswith('sentinel') else (1.,)
    return [(lam,m,g) for lam in (.12,1.2) for m in (.2,.75) for g in gains]


def loss(p,t,method):
    _,_,y,g,i,j,_,_=t
    if method.startswith('open') or method=='true own restart':
        return ex.error(p[:,:,0],y[:,:,0],g)
    # All eligible donors in one culture have the same number of paired
    # sentinels when each canonical donor appears exactly once.
    return ex.error(p[:,:,0],y[i,:,0],g[i])


def run(study):
    methods=('open pool direct','open pool two','open pool kernel','observable direct','observable kernel','sentinel transferred','sentinel raw')
    jv=prepare(study,'val');jt=prepare(study,'test')
    choices={}
    for idx, (tr,va) in enumerate(jv):
        conf={}
        for method in methods:
            candidates=[]
            for c in configs(method):
                score=loss(model(tr,va,method,c),va,method)
                candidates.append((np.mean(list(score.values())),c))
            conf[method]=min(candidates)[1]
        choices[str(idx)]=conf
    Path(study+'-pool-lock.json').write_text(json.dumps(choices,indent=2))
    errors={};arrays={}
    for idx,(tr,te) in enumerate(jt):
        conf=choices[str(idx)].copy()
        conf['open pool skip']=conf['open pool two']
        conf['true own restart']=conf['open pool two']
        for method,config in conf.items():
            p=model(tr,te,method,config)
            arrays[str(idx)+'/'+method]=p[:,:,0]
            for g,v in loss(p,te,method).items():
                errors.setdefault(method,{}).setdefault(g,[]).append(v)
    np.savez_compressed(study+'-pools.npz',**arrays)
    detail={k:{g:float(np.sqrt(np.mean(vv))) for g,vv in d.items()} for k,d in errors.items()}
    score={k:float(np.sqrt(np.mean(np.array(list(d.values()))**2))) for k,d in detail.items()}
    Path(study+'-pools.json').write_text(json.dumps({'rmse':score,'cultures':detail,'configs':choices},indent=2))
    print(study,score,flush=True)


if __name__=='__main__':
    for st in ('Cuomo','Jerber'):
        run(st)
