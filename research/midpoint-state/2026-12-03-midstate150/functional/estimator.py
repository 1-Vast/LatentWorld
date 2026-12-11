"""Action-observable projection of a cross-fitted, first-leg innovation."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve
from geometry import observable_basis


def cross(x,y):
    return (x[:,:,None]*y[:,None,:]).reshape(len(x),-1)


class Ridge:
    def __init__(self,x,y,weights,alpha):
        self.center=np.average(x,axis=0,weights=weights)
        self.scale=np.maximum(np.sqrt(np.average((x-self.center)**2,axis=0,weights=weights)),.08)
        self.mean=np.average(y,axis=0,weights=weights)
        z=(x-self.center)/self.scale
        self.coef=solve((z.T*weights)@z+alpha*np.eye(x.shape[1]),(z.T*weights)@(y-self.mean),assume_a="pos")

    def __call__(self,x):
        return self.mean+((x-self.center)/self.scale)@self.coef


def center_groups(x,keys):
    out=np.empty_like(x)
    for k in np.unique(keys):
        mask=keys==k
        out[mask]=x[mask]-x[mask].mean(axis=0)
    return out


def corr(a,b,axis=0):
    a=a-a.mean(axis=axis,keepdims=True)
    b=b-b.mean(axis=axis,keepdims=True)
    return (a*b).sum(axis)/np.maximum(1e-10,np.sqrt((a*a).sum(axis)*(b*b).sum(axis)))


DEFAULT=dict(shape=1,context=1.,alpha=12.,within=.35,origins=3,quad=.15,interaction=.3,
             rank=2,predict=.5,reliable=.35,sensitive=.7,scale=.85,teacher=.45,
             shrink=.7,strength=.85,nonlinear=.25,readout=10.,origin_cross=.2,
             modulate=.15,timing=.15,shift=.15,readout_state=.3,
             within_state=.4,align=.25,clip=3.,geom=.7)


class Study:
    def __init__(self,p):
        self.p=p
        self.x=p.x-np.array([8,.3,.3])
        self.within=center_groups(self.x,p.g)
        self.t=np.log1p(p.t/24)[:,None]
        self.context=np.column_stack([p.lines,self.t,self.t**2,p.lines*self.t])

    @lru_cache(maxsize=400)
    def common(self,train):
        p=self.p
        i=np.array(train)
        train_means=[]
        for a in (0,1):
            rows=i[p.a[i]==a]
            train_means.append(Ridge(self.context[rows],p.y[rows],p.weights(rows),16.)(self.context))
        return np.column_stack(train_means)

    @lru_cache(maxsize=720)
    def raw(self,train,shape,context,alpha,within,origins,quad,interaction):
        i=np.array(train)
        p=self.p
        q=np.column_stack([p.lines,self.t,context*p.lines*self.t,self.t**2/(1+.4*self.t)])
        if shape>=2:
            q=np.column_stack([q,np.exp(-((self.t-1.45)/.7)**2)])
        xx=self.x[:,:origins]
        wxx=self.within[:,:origins]
        f=np.column_stack([q,xx,within*wxx,quad*np.tanh(xx)**2,interaction*cross(xx,p.lines)])
        w=p.weights(i)
        ref=Ridge(q[i],p.m[i],w,12.)
        org=Ridge(f[i],p.m[i]-ref(q[i]),w,alpha)
        return ref(q),org(f)

    def first(self,c,ids):
        keys=('shape','context','alpha','within','origins','quad','interaction')
        params=tuple(c[k] for k in keys)
        base,forecast=self.raw(tuple(ids),*params)
        cvbase=base.copy()
        cv=forecast.copy()
        p=self.p
        for b in np.unique(p.batch[ids]):
            train=ids[p.batch[ids]!=b]
            test=ids[p.batch[ids]==b]
            ref,delta=self.raw(tuple(train),*params)
            cvbase[test],cv[test]=ref[test],delta[test]
        return base,forecast,cvbase,cv

    def projection(self,c,i,raw,forecast,baseline):
        p=self.p
        std=np.maximum(.03,raw[i].std(axis=0))**c['scale']
        target=raw/std
        pred=forecast/std
        rho=np.clip(corr(target[i],pred[i]),0,1)
        reps=[]
        for g in p.blocks(i):
            if all((p.half[g]==k).sum()>=2 for k in (0,1)):
                reps.append([target[g[p.half[g]==k]].mean(0) for k in (0,1)])
        reps=np.array(reps)
        rel=np.clip(corr(reps[:,0],reps[:,1]),0,1) if len(reps)>2 else np.zeros(raw.shape[1])
        slopes=[]
        for action in (0,1):
            a=i[p.a[i]==action]
            model=Ridge(target[a],p.y[a]-baseline[a,action],p.weights(a),12.)
            slopes.append(model.coef/model.scale)
        contrast=slopes[1]-slopes[0]
        contrast=contrast/max(.015,np.linalg.norm(contrast))
        basis=observable_basis(c,target[i],p.weights(i),rho,rel,contrast)
        return SimpleNamespace(basis=basis,std=std,repeat=rel,predict=rho,sensitivity=contrast)

    def fit(self,c,ids):
        p=self.p
        baseline=self.common(tuple(ids))
        base,pred,cvbase,cv=self.first(c,ids)
        residual=p.m-cvbase
        projection=self.projection(c,ids,residual,cv,baseline)
        def latent(delta):
            norm=delta/projection.std
            bounded=c['clip']*np.tanh(norm/c['clip'])
            return ((1-c['nonlinear'])*norm+c['nonlinear']*bounded)@projection.basis
        def features(z):
            return np.column_stack([z,c['origin_cross']*cross(z,self.x[:,:2]),
                c['modulate']*z**2,c['timing']*z*self.t,c['readout_state']*cross(z,p.lines)])
        open_z=latent(pred)
        teacher_z=latent(p.m-base)
        zeros=np.zeros_like(open_z)
        spread=np.maximum(self.x[ids].std(axis=0),.1)
        dist=np.sqrt(np.mean(((self.x-self.x[ids].mean(axis=0))/spread)**2,axis=1))
        gate=(1/(1+c['shift']*np.maximum(dist-1,0)))[:,None]
        def exposed(z):
            return c['strength']*gate*((1-c['within_state'])*z+c['within_state']*center_groups(z,p.g))
        open_z=exposed(open_z)
        teacher_z=exposed(teacher_z)
        train_o=exposed(latent(cv))
        train_t=exposed(latent(residual))
        f0=features(zeros)
        models=[]
        for a in (0,1):
            ii=ids[p.a[ids]==a]
            w=p.weights(ii)
            y=p.y[ii]-baseline[ii,a]
            train_x=np.vstack([features(train_o)[ii],features(train_t)[ii]])
            weights=np.concatenate([w*(1-c['teacher']),w*c['teacher']])
            model=Ridge(train_x,np.tile(y,2),weights,c['readout'])
            models.append(model)
        # The offset is fixed by the reference: zero innovation yields the frozen common response.
        def deploy(z):
            f=features(z)
            deltas=np.column_stack([model(f)-model(f0) for model in models])
            pooled=deltas.mean(axis=1,keepdims=True)
            return baseline+c['shrink']*((1-c['align'])*deltas+c['align']*pooled)
        return SimpleNamespace(open=deploy(open_z),common=baseline,measured=deploy(teacher_z),open_z=open_z,
            teacher_z=teacher_z,deploy=deploy,base=base,delta=pred,projection=projection,models=models)
