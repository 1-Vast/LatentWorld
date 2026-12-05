"""Conditional empirical distributions over future group observations from baseline measurement blocks."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import softmax

RANKS=(1,2,3,4,6,8,12,24,48,96)
TEMPS=(.06,.16,.4,1.,2.5)
CANDIDATES=[(RANKS[(13*i%50)//5],TEMPS[(13*i%50)%5],(.5,.35,.2,.125,.08)[i%5]) for i in range(50)]
PENALTIES=(.001,.01,.1,1.,10.,100.)

class Axis:
    def __init__(self,x,weights):
        self.mean=np.average(x,axis=0,weights=weights)
        wide=np.argsort(-self.mean,kind="stable")[:1024]
        variance=np.average((x[:,wide]-self.mean[wide])**2,axis=0,weights=weights)
        self.index=wide[np.argsort(-variance,kind="stable")[:128]]
        self.scale=np.sqrt(np.average((x[:,self.index]-self.mean[self.index])**2,axis=0,weights=weights))
        self.scale[self.scale<1e-8]=1
        self.train=self.linear(x)
        self.basis=np.linalg.svd(self.train*np.sqrt(weights[:,None]),full_matrices=False)[2].T
        self.z=self.train@self.basis
        self.distance_scale={}
    def linear(self,x):
        return (x[:,self.index]-self.mean[self.index])/self.scale
    def distance(self,x,rank):
        z=self.z[:,:rank]
        if rank not in self.distance_scale:
            d=pdist(z,"sqeuclidean")
            pos=d[d>1e-12]
            self.distance_scale[rank]=np.median(pos) if len(pos) else 1.
        query=self.linear(x)@self.basis[:,:rank]
        return cdist(query,z,"sqeuclidean")/self.distance_scale[rank]

class Belief:
    def __init__(self,blocks,y,weights=None):
        self.y=np.asarray(y,float)
        self.prior=np.ones(len(y),float) if weights is None else np.asarray(weights,float)
        self.prior=self.prior/self.prior.sum()
        self.axes={k:Axis(v,self.prior) for k,v in blocks.items()}
        self.common=self.prior@self.y
    def weights(self,blocks,n,accepted):
        w=np.tile(self.prior,(n,1));cache={}
        if not blocks:return w
        for rank,temp,step in accepted:
            if rank not in cache:
                total=np.zeros_like(w)
                available=np.zeros(n,int)
                for key,values in blocks.items():
                    seen=np.isfinite(values).all(1)
                    if seen.any():
                        total[seen]+=self.axes[key].distance(values[seen],rank)
                        available[seen]+=1
                cache[rank]=total/np.maximum(available[:,None],1)
            candidate=softmax(np.log(self.prior)[None,:]-cache[rank]/temp,axis=1)
            w=(1-step)*w+step*candidate
        return w
    def direct(self,blocks,penalty,simplex):
        x=np.column_stack([self.axes[k].train for k in blocks]);q=np.column_stack([self.axes[k].linear(v) for k,v in blocks.items()])
        weighted=x*self.prior[:,None]**.5
        v=(self.y-self.common)*self.prior[:,None]**.5
        if x.shape[1]>len(x):
            coef=weighted.T@np.linalg.solve(weighted@weighted.T+penalty*np.eye(len(x)),v)
        else:
            coef=np.linalg.solve(weighted.T@weighted+penalty*np.eye(x.shape[1]),weighted.T@v)
        pred=q@coef+self.common
        if simplex:
            sorted_x=np.sort(pred,axis=1)[:,::-1]
            css=(sorted_x.cumsum(1)-1)/np.arange(1,pred.shape[1]+1)
            rho=(sorted_x>css).sum(1)-1
            pred=np.maximum(0,pred-css[np.arange(len(pred)),rho,None])
        return pred

def error(pred,y):
    return ((pred-y)**2).mean(1)

def energy(w,y,observed):
    scale=np.sqrt(y.shape[1])
    return ((w*cdist(observed,y)).sum(1)-.5*((w@cdist(y,y))*w).sum(1))/scale

