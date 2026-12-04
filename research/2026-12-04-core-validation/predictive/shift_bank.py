"""An origin-conditioned distribution over observed training RNA changes."""
from itertools import combinations

import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist


def center_menu(y):
    return y - y.mean(axis=1, keepdims=True)


def kernel(x, q):
    scale = np.median(cdist(x, x, "sqeuclidean")[np.triu_indices(len(x), 1)])
    return np.exp(-cdist(q, x, "sqeuclidean") / max(scale, 1.e-9))


def ridge(x, y, q, penalty=1., nonlinear=False):
    k = kernel(x, x) if nonlinear else x @ x.T / x.shape[1]
    query = kernel(x, q) if nonlinear else q @ x.T / x.shape[1]
    reg = penalty * max(k.trace()/len(x), 1.e-8)
    return query @ np.linalg.solve(k + reg*np.eye(len(x)), y)


def rep_distance(first, second):
    delta = first - second
    products, counts = [], []
    for i,j in combinations(range(delta.shape[1]), 2):
        ok = np.isfinite(delta[:,i]) & np.isfinite(delta[:,j])
        if ok.sum() >= 2:
            a,b = delta[ok,i],delta[ok,j]
            products.append(np.mean((a-a.mean())*(b-b.mean())))
            counts.append(int(ok.sum()))
    if not products:
        return np.nan,0
    return max(float(np.average(products,weights=counts)),0.),min(counts)


def fit_distance(source, shift, repeats, ids, stages, objective):
    """Leave each training lineage out of the supervised distance fit in turn."""
    _,s,v = np.linalg.svd(source,full_matrices=False)
    rank = min(4,max(1,int(np.sum(s>1.e-7))))
    axes = v[:rank].T
    z = source @ axes
    pairs = [(i,j) for i,j in combinations(range(len(ids)),2)
             if ids[i]!=ids[j] and stages[i]==stages[j]]
    u = np.ones(rank)/rank
    if not pairs:
        return axes,u,0
    i,j=np.array(pairs).T
    diff=(z[i]-z[j])**2
    md=np.mean((shift[i]-shift[j])**2,axis=1)
    features=[rep_distance(repeats[a],repeats[b]) for a,b in pairs]
    yd=np.array([v[0] for v in features])
    scores=[]
    for g in np.unique(ids):
        valid=(ids[i]!=g)&(ids[j]!=g)&np.isfinite(yd)
        if valid.sum()<2 or objective=="uniform":
            scores.append(u/np.maximum(diff.mean(axis=0),1.e-7))
            continue
        vscale=np.maximum(diff[valid].mean(axis=0),1.e-7)
        design=np.minimum(diff[valid]/vscale,16.)
        d=md[valid]/max(md[valid].mean(),1.e-7)
        y=yd[valid]/max(yd[valid].mean(),1.e-7)
        target={"rna":d,"utility":y,"joint":(d+y)/2}[objective]
        scale=np.sqrt(len(design)/4.)
        beta=nnls(np.vstack((design,scale*np.eye(rank))),np.r_[target,scale*u])[0]
        scores.append(beta/vscale)
    return axes,np.mean(scores,axis=0),min(count for _,count in features)


class ShiftBank:
    """One action/time protocol selects a bank; an origin query produces weights."""
    def __init__(self,x,mid,utility,rep,ids,stage,objective="joint"):
        self.stage=stage.copy()
        self.cols=np.argsort(-(x.var(0)+(mid-x).var(0)),kind="stable")[:128]
        self.scale=np.maximum(np.vstack((x,mid))[:,self.cols].std(0),.2)
        origin=x[:,self.cols]/self.scale
        shifts=(mid-x)[:,self.cols]/self.scale
        self.counts={}
        self.means={}
        self.utility={}
        self.resid=np.zeros_like(utility)
        self.origin=np.zeros_like(origin)
        self.d=np.zeros_like(shifts)
        for t in np.unique(stage):
            ix=stage==t
            self.means[t]=(origin[ix].mean(0),shifts[ix].mean(0))
            self.utility[t]=utility[ix].mean(0)
            self.origin[ix]=origin[ix]-self.means[t][0]
            self.d[ix]=shifts[ix]-self.means[t][1]
            self.resid[ix]=center_menu(utility[ix]-self.utility[t])
            self.counts[t]=int(ix.sum())
        self.axes,self.beta,self.min_tech=fit_distance(self.origin,self.d,rep,ids,stage,objective)
        self.z=self.origin@self.axes
        k=kernel(self.d,self.d)
        self.read_weights=np.linalg.solve(k+np.eye(len(k)),self.resid)
        self.readouts=k@self.read_weights

    def initial(self,x,stage):
        return np.asarray([v[self.cols]/self.scale-self.means[t][0] for v,t in zip(x,stage)])

    def step(self,x,stage):
        z=self.initial(x,stage)@self.axes
        weights=[]
        for q,t in zip(z,stage):
            ix=self.stage==t
            cost=((q-self.z[ix])**2)@self.beta
            w=np.exp(-(cost-cost.min()))
            weights.append(w/w.sum())
        return weights

    def read(self,weights,stage,response=None):
        response=self.readouts if response is None else response
        return np.stack([self.utility[t]+(w-1/len(w))@response[self.stage==t] for w,t in zip(weights,stage)])

    def displacement(self,weights,stage):
        return np.stack([self.means[t][1]+w@self.d[self.stage==t] for w,t in zip(weights,stage)])
