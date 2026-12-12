"""Fit two anchored response coordinates and transfer their admissible private direction once."""
from dataclasses import dataclass

import numpy as np

from bridge_direct import ridge,swap
from bridge_support import Bounds,eqs,Shared
from ustat_data import SEEDS

RADII=((2.,.25),(2.,.1),(2.,1.),(1.,.25),(4.,.25))


class Frame:
    def __init__(self,x,anchor,sign):
        self.mean,self.spread=anchor
        self.base=x.mean(0)
        z=x-self.base
        z=z-z.mean(1,keepdims=True)
        _,s,vt=np.linalg.svd(z,full_matrices=False)
        if s[0]<1.e-10 or self.spread<1.e-10:
            raise ValueError('no variation at the origin')
        v=vt[0]
        self.axis=sign*v*np.sign(v[np.argmax(abs(v))])*np.sqrt(len(x))/s[0]
        self.gap=float(1-s[1]/s[0])

    def __call__(self,x):
        m=(x.mean(-1)-self.mean)/self.spread
        return np.stack([m,(x-self.base)@self.axis,np.ones_like(m)],-1)


def linear(x,y,penalty=0.):
    if penalty:
        w=np.linalg.solve(x.T@x+np.diag([penalty*len(x)]*2+[0]),x.T@y)
    else:
        w=np.linalg.lstsq(x,y,rcond=1.e-11)[0]
    return w.T


def edge(x,y,penalty=0.):
    f=linear(x,y[:,:2],penalty)
    return np.vstack((f,[0.,0.,1.]))


def fit_frame(source,target,role,signs):
    m=np.concatenate([source[:,0],target[:,0]]).mean(1)
    anchor=m.mean(),m.std()
    a,b=[Frame(x[:,0],anchor,s) for x,s in zip((source,target),signs)]
    # Directly preserve the common raw mean for every decoded state.
    train=np.concatenate([source]+([] if role is None else [role[:,1:]]),1).reshape(-1,source.shape[-1])
    decoder=linear(a(train),train)
    decoder+=np.array([anchor[1],0.,anchor[0]])-decoder.mean(0)
    return a,b,decoder


@dataclass
class Path:
    source: np.ndarray
    target: np.ndarray
    active: np.ndarray | None
    origin: Frame
    destination: Frame
    decoder: np.ndarray
    reference: np.ndarray
    receiving: np.ndarray
    left: np.ndarray
    arm: np.ndarray | None
    outcome: np.ndarray
    spectra: np.ndarray

    @property
    def paired(self):
        return self.arm is not None

    def input(self,q,refresh):
        y=self.destination(q)
        return y if self.paired or refresh else y@self.receiving.T

    def family(self,cap=2.,slack=.25,anchor_only=False):
        L,b=eqs(self.reference,self.receiving)
        if anchor_only:
            L,b=L[:3],b[:3]
        return Bounds(L,b,cap,slack)

    def read(self,z):
        return z@self.outcome.T@self.decoder.T


def fit(source,target,role=None,penalty=0.,signs=(1.,1.)):
    assert source.shape[1]==3 and target.shape[1]==2
    a,b,decoder=fit_frame(source,target,role,signs)
    s,r=a(source),b(target)
    frames=[s[:,0],s[:,1],r[:,0]]
    first=edge(s[:,0],s[:,1],penalty)
    last=edge(s[:,1],s[:,2],penalty)
    cal=edge(r[:,0],r[:,1],penalty)
    arm=None
    if role is None:
        output=last
    else:
        rr=a(role)
        np.testing.assert_allclose(rr[:,0],s[:,0],atol=1.e-12)
        frames.append(rr[:,1])
        arm=np.stack([edge(rr[:,0],rr[:,1],penalty),edge(rr[:,1],rr[:,2],penalty)])
        output=arm[1]@arm[0]-last@first
    ev=np.stack([np.linalg.svd(t,compute_uv=False) for t in frames])
    return Path(s,r,None if role is None else rr,a,b,decoder,first,cal,last,arm,output,ev)


def interval(model,K,z):
    interval=np.stack([K.interval(t) for t in z])
    point=z.copy()
    point[:,1]=interval.mean(1)
    sides=np.repeat(z[:,None],2,1)
    sides[:,:,1]=interval
    raw=model.read(point)
    spans=np.sort(model.read(sides).mean(2),axis=1)
    return raw,spans,point


def certificate(model,K,z,point):
    """Evaluate the genuinely shared forecast difference before taking separate supports."""
    c=model.decoder.mean(0)
    observed=[]
    primary=[]
    branches=[]
    for v in z:
        state=Shared.start(v,K)
        if model.paired:
            left=state.advance(model.reference).advance(model.left)
            right=state.advance(model.arm[0]).advance(model.arm[1])
            pair=right.contrast(left)
            direct=state.advance(model.outcome)
            # Branch order and the compiled slope have identical affine predictions.
            for a,b in zip((pair.base,pair.loading),(direct.base,direct.loading)):
                np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-10)
            u=right.interval(c)
            v=left.interval(c)
            observed.append(u-v[::-1])
            primary.append(pair.interval(c))
            branches.append([v,u])
        else:
            primary.append(state.advance(model.left).interval(c))
    primary=np.array(primary)
    np.testing.assert_allclose(model.read(point).mean(1),primary.mean(1),atol=1.e-8)
    if model.paired:
        observed=np.array(observed)
        assert (np.ptp(primary,axis=1)<=np.ptp(observed,axis=1)+1.e-7).all()
        np.testing.assert_allclose(observed.mean(1),primary.mean(1),atol=1.e-8)
    return primary,np.asarray(observed),np.asarray(branches)


def alternatives(model,q,source,target,role,groups,held,refresh):
    z=model.input(q,refresh)
    K=model.family()
    p,box,point=interval(model,K,z)
    measured,separate,arms=certificate(model,K,z,point)
    np.testing.assert_allclose(measured,box,atol=1.e-8)
    predictions={'shared':p}
    meta={'z':z,'point':point,'box':box,'independent':separate,'branches':arms,
          'L':K.L,'b':K.b,'s':K.s,'radius2':np.array(K.err2),'minimizer':K.point,'designs':model.spectra,
          'origin_axis':model.origin.axis,'origin_base':model.origin.base,'target_axis':model.destination.axis,
          'target_base':model.destination.base,'anchor':np.array([model.origin.mean,model.origin.spread]),
          'decoder':model.decoder,'reference':model.reference,'receiving':model.receiving,
          'last':model.left,'outcome':model.outcome}
    if model.paired:
        meta['active']=model.arm
        for k,(a,b) in enumerate(((model.reference,model.left),model.arm)):
            meta[f'first_{k}']=point@a.T@model.decoder.T
            meta[f'last_{k}']=point@a.T@b.T@model.decoder.T
        np.testing.assert_allclose(meta['last_1']-meta['last_0'],p,atol=1.e-8)
    else:
        meta['first']=z@model.decoder.T
    for label,v in [('minimum',z@K.point),('drop',np.zeros(len(q))),('identity',z[:,1])]:
        x=z.copy()
        x[:,1]=v
        predictions[label]=model.read(x)
    anchor=model.family(anchor_only=True)
    predictions['anchor_only']=interval(model,anchor,z)[0]
    link=linear(model.target[:,0],model.source[:,0,1:2])
    paired=z.copy()
    paired[:,1]=z@link[0]
    predictions['paired_map']=model.read(paired)
    source_z=model.origin(q)
    if not model.paired and not refresh:
        source_z=source_z@model.reference.T
    predictions['raw_axis']=model.read(source_z)
    reg=fit(source,target,role,penalty=.1)
    predictions['regular']=interval(reg,reg.family(),reg.input(q,refresh))[0]
    # Refit under both arbitrary sign reversals.
    for i,signs in enumerate(((-1.,1.),(1.,-1.))):
        test=fit(source,target,role,signs=signs)
        u,v,_=interval(test,test.family(),test.input(q,refresh))
        np.testing.assert_allclose(p,u,atol=2.e-7,rtol=1.e-9)
        np.testing.assert_allclose(v,box,atol=2.e-7,rtol=1.e-9)
    for n,(cap,slack) in enumerate(RADII[1:]):
        predictions['variant_'+str(n)],meta['box_'+str(n)],_=interval(model,model.family(cap,slack),z)
    common=model.target[:,0 if model.paired else 1].mean(0)
    predictions['common']=interval(model,K,np.broadcast_to(common,z.shape))[0]
    predictions['bypass']=interval(model,K,model.destination(q))[0] if not model.paired else predictions['raw_axis']
    for seed in SEEDS:
        random=target.copy()
        j=swap(groups,seed)
        random[:,1]=target[j,1]
        wrong=fit(source,random,role)
        predictions['wrong_link_'+str(seed)]=interval(wrong,wrong.family(),wrong.input(q,refresh))[0]
        j=swap(held,seed)
        swapped=p[j].copy()
        swapped[j==np.arange(len(j))]=np.nan
        predictions['wrong_cut_'+str(seed)]=swapped
    return predictions,meta,K
