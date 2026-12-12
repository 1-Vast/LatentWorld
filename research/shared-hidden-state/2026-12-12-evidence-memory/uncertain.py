"""Predict marginal moments of a population and its history on supported edges."""
from typing import NamedTuple

import numpy as np


class State(NamedTuple):
    v: np.ndarray
    h: np.ndarray
    p: np.ndarray
    c: np.ndarray
    r: np.ndarray


def initial(q):
    q = np.asarray(q,float)
    return State(q,*(np.zeros_like(q) for _ in range(4)))


class Edge:
    """Fit on centered reference coordinates only. h is the previous mean or lag."""

    def __init__(self,x,y,h=None,*,pooled=False,kernel=True):
        x,y = np.asarray(x,float),np.asarray(y,float)
        if x.shape!=y.shape or x.ndim!=2 or len(x)<2 or x.shape[1]<1:
            raise ValueError('at least two aligned reference populations required')
        if h is not None and h.shape!=x.shape:
            raise ValueError('expected one equally wide history per row')
        z = np.stack((x,np.zeros_like(x) if h is None else h,y))
        if not np.isfinite(z).all():
            raise ValueError('nonfinite reference')
        n = len(x)-1
        gram = np.einsum('ind,jnd->dij',z,z)/n
        prior = gram.mean(0)
        mix = 0. if pooled else n/(n+12.)
        cov = mix*gram+(1-mix)*prior+np.diag(np.maximum(.01*np.diag(prior),1e-12))
        self.a,self.b = np.linalg.solve(cov[:,:2,:2],cov[:,:2,2,None])[:,:,0].T
        self.noise = cov[:,2,2]-self.a*cov[:,0,2]-self.b*cov[:,1,2]
        self.x = x
        var = np.mean(x*x,0)
        self.length2 = (var+.05*var.mean()+1e-12)*x.shape[1]
        self.kernel = kernel
        self.weight = np.zeros_like(x)
        if kernel:
            scaled = x/np.sqrt(self.length2)
            g = scaled@scaled.T
            self.dist = np.maximum(g.diagonal()[:,None]+g.diagonal()-2*g,0.)
            residual = y-x*self.a-z[1]*self.b
            self.weight = np.linalg.solve(np.exp(-.5*self.dist)+.5*np.eye(len(x)),residual)

    def moments(self,v,p,point):
        """Kernel mean, marginal variance and expected derivative on the same axis."""
        delta = self.x[None]-v[:,None]
        L = self.length2
        if point or not p.any():
            k = np.exp(-.5*np.sum(delta**2/L,axis=2))
            return k@self.weight,0.,0.
        one = L+p
        u = delta/one[:,None]
        logdet = np.log1p(p/L).sum(1,keepdims=True)
        k = np.exp(-.5*(logdet+np.sum(u*delta,2)))
        mean = k@self.weight
        gradient = np.einsum('bi,bid,id->bd',k,u,self.weight)
        # Product of two kernels is a narrower kernel times a fixed distance factor.
        z = delta/np.sqrt(L+2*p[:,None])
        g = z@z.transpose(0,2,1)
        diag = np.diagonal(g,axis1=1,axis2=2)
        pair = diag[:,:,None]+diag[:,None]+2*g
        norm = np.log1p(2*p/L).sum(1)
        second = np.exp(-.5*norm[:,None,None]-.25*(self.dist+pair))
        variance = np.sum((second@self.weight)*self.weight,1)-mean**2
        return mean,np.maximum(variance,0.),gradient

    def step(self,state,previous,*,point=False,lag=False):
        v,h,p,c,r = state
        a,b = self.a,self.b
        delta,var,grad = self.moments(v,p,point) if self.kernel else (0.,0.,0.)
        mu = a*v+b*h+delta
        t = 0 if lag else previous
        new_h = (v+t*h)/(t+1)
        new_r = (p+2*t*c+t*t*r)/(t+1)**2
        # Gaussian integration by parts for covariance with the innovation.
        new_c = ((a+grad)*(p+t*c)+b*(c+t*r))/(t+1)
        new_p = a*a*p+2*a*b*c+b*b*r+var+2*grad*(a*p+b*c)+self.noise
        return State(mu,new_h,new_p,new_c,new_r)
