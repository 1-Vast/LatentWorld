"""Estimate how much local evidence and unexplained history to use on each edge."""
from copy import copy
import numpy as np

from panels import digest
from uncertain import Edge,initial


def choose(M,mode='full'):
    """Minimize [1,u,v] M [1,u,v]^T over the ordered gains or a specified side."""
    scale = np.max(np.abs(M))
    if scale:
        M = M/scale
    def root(a,b):
        return float(np.clip(-b/a,0.,1.)) if a>1.e-15 else 0.
    local = (root(M[1,1],M[0,1]),0.)
    full = (1.,root(M[2,2],M[0,2]+M[1,2]))
    if mode=='local':
        return local
    if mode=='return':
        return full
    diagonal = root(M[1:,1:].sum(),M[0,1:].sum())
    options = [local,full,(diagonal,diagonal)]
    u,v = np.linalg.lstsq(M[1:,1:],-M[0,1:],rcond=1e-12)[0]
    if 0.<=v<=u<=1.:
        options.append((float(u),float(v)))
    def risk(uv):
        r = np.array((1.,*uv))
        return r@M@r
    return min(options,key=risk)


class Candidates:
    def __init__(self,x,y,h):
        self.s = Edge(x,y,pooled=True,kernel=False)
        self.l = Edge(x,y)
        self.a = self.l if h is None else Edge(x,y,h)
        h = np.zeros_like(x) if h is None else h
        n = len(x)-1
        def moment(v,w,diag):
            value = (v*w).sum(0)/n
            center = value.mean()
            floor = max(.01*center,1.e-12) if diag else 0.
            return (n*value+12*center)/(n+12)+floor
        self.vx = moment(x,x,True)
        self.vh = moment(h,h,True)
        self.cross = moment(x,h,False)

    def fuse(self,u,v):
        s,l,a = self.s,self.l,self.a
        e = copy(a)
        e.a = s.a+u*(l.a-s.a)+v*(a.a-l.a)
        e.b = v*a.b
        e.weight = u*l.weight+v*(a.weight-l.weight)
        da,db = e.a-a.a,e.b-a.b
        e.noise = a.noise+da*da*self.vx+db*db*self.vh+2*da*db*self.cross
        return e

    def residuals(self,state,y):
        # Same kernel for L and A. Only their fitted weights differ.
        v,h,p = state[:3]
        diff = self.l.x[None]-v[:,None]
        t = self.l.length2
        determinant = np.log1p(p/t).sum(1,keepdims=True)
        k = np.exp(-.5*(determinant+np.sum(diff**2/(t+p[:,None]),2)))
        pooled = self.s.a*v
        local = self.l.a*v+k@self.l.weight
        full = self.a.a*v+self.a.b*h+k@self.a.weight
        return np.stack((pooled-y,local-pooled,full-local),1)


def calibrate(x,groups):
    """Fit edge risks only on training blocks. Each held validation prefix starts at its origin."""
    ids = sorted(set(groups),key=lambda k:digest('trust/'+k))
    length = x.shape[1]-1
    terms = {j:[] for j in range(length)}
    terms['direct'] = []
    if length==2:
        terms['observed'] = []
    for j in range(min(4,len(ids))):
        val = np.isin(groups,ids[j::4])
        if (~val).sum()<2:
            return {k:None for k in terms}
        ref = x[~val].mean(0)
        tr,q = x[~val]-ref,x[val]-ref
        def record(k,errors):
            for g in ids[j::4]:
                r = errors[groups[val]==g]
                terms[k].append(np.einsum('nid,njd->ij',r,r)/(r.shape[0]*r.shape[-1]))
        current = initial(q[:,0])
        for i in range(length):
            h = tr[:,:i].mean(1) if i else None
            fit = Candidates(tr[:,i],tr[:,i+1],h)
            record(i,fit.residuals(current,q[:,i+1]))
            if i+1<length:
                current = fit.a.step(current,i)
            if length==2 and i==1:
                observed = initial(q[:,1])._replace(h=q[:,0])
                record('observed',fit.residuals(observed,q[:,2]))
        if length>1:
            whole = Candidates(tr[:,0],tr[:,-1],None)
            record('direct',whole.residuals(initial(q[:,0]),q[:,-1]))
        else:
            terms['direct'] = terms[0]
    return {k:np.mean(v,0) for k,v in terms.items()}


def gains(gram,mode='full'):
    return (1.,0.) if gram is None else choose(gram,mode)


def prepare(paths,groups):
    """Each path is [rows,time,features]. Disconnected edges arrive as separate paths."""
    joined = len(paths)==1
    banks,risks = [],[]
    for x,g in zip(paths,groups):
        fit = calibrate(x,g)
        tr = x-x.mean(0)
        for i in range(x.shape[1]-1):
            banks.append(Candidates(tr[:,i],tr[:,i+1],tr[:,:i].mean(1) if i else None))
            risks.append(fit[i])
    direct = Candidates(tr[:,0],tr[:,-1],None) if joined else None
    return banks,risks,direct,fit if joined else {}


def rollout(q,banks,risks,mode='full'):
    s = initial(q)
    path,weights = [],[]
    for j,(b,m) in enumerate(zip(banks,risks)):
        uv = (1.,.5) if mode=='half' and m is not None else gains(m,mode)
        e = b.fuse(*uv)
        s = e.step(s,j)
        assert np.isfinite(s).all() and (s.p>0).all() and (s.p*s.r-s.c**2>=-1.e-9).all()
        path.append(s)
        weights.append(uv)
    return path,weights
