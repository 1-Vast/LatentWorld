"""Physical-time reference curves, optional RNA phase posteriors, continuous residual memory."""
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta

from clock_head import learn,prepare


DEFAULT=dict(reference=False,decay="none",phase="calendar",integrate=False,carry=False,modes=False,multilag=False,smooth=False)


class Model:
    def __init__(self,histories,times,genes):
        self.x=histories
        self.times=np.asarray(times,float)
        self.h=float(np.median(np.diff(self.times)))
        self.span=self.times[-1]-self.times[0]
        self.mean=histories.mean(0)
        time_labels=.05+.9*(self.times-self.times[0])/self.span
        flat=histories.reshape(-1,len(genes))
        self.clock=learn(prepare(flat,genes),flat,np.tile(time_labels,len(histories)),3)
        centered=(histories-self.mean).reshape(-1,len(genes))
        self.basis=np.empty((len(genes),0))
        if len(histories)>1 and np.linalg.norm(centered)>1e-8:
            self.basis=np.linalg.svd(centered,full_matrices=False)[2][:8].T

    @lru_cache(maxsize=2)
    def anchors(self,smooth):
        if not smooth or len(self.times)<3:
            return self.mean
        dt=np.diff(self.times)/self.h
        diff=np.zeros((len(dt)-1,len(self.times)))
        for j,(a,b) in enumerate(zip(dt[:-1],dt[1:])):
            diff[j,j:j+3]=[1/a,-1/a-1/b,1/b]
        return np.linalg.solve(np.eye(len(self.times))+.1*diff.T@diff,self.mean)

    def reference(self,phase,smooth):
        day=np.clip(phase,self.times[0],self.times[-1])
        i=np.searchsorted(self.times,day,side="right").clip(1,len(self.times)-1)-1
        alpha=(day-self.times[i])/(self.times[i+1]-self.times[i])
        m=self.anchors(smooth)
        return ((1-alpha[...,None])*m[i]+alpha[...,None]*m[i+1]).mean(axis=1)

    @lru_cache(maxsize=4)
    def rates(self,axes,multilag):
        fallback=float(np.log(2))
        if not self.basis.shape[1]:
            return fallback,np.array([])
        y=self.x-self.mean
        def fit(data):
            # Equal weights for each lag, then each source time and history.
            blocks=[]
            for lag in range(1,len(self.times) if multilag else 2):
                first,last=data[:,:-lag],data[:,lag:]
                sq=(first*first).mean(axis=(0,2))
                cross=(first*last).mean(axis=(0,2))
                dt=(self.times[lag:]-self.times[:-lag])/self.h
                blocks.append((sq,cross,dt))
            def loss(k):
                return np.mean([(sq*np.exp(-2*k*dt)-2*cross*np.exp(-k*dt)).mean() for sq,cross,dt in blocks])
            best=minimize_scalar(loss,method="bounded",bounds=(0.,8.),options={"xatol":1e-7})
            return min([0.,float(best.x),8.],key=loss)
        shared=fit(y)
        directional=np.array([.5*shared+.5*fit((y@v)[...,None]) for v in self.basis.T]) if axes else np.array([])
        return shared,directional

    def memory(self,residual,dt,cfg):
        if cfg["decay"]=="none":
            return residual
        if cfg["decay"]=="fixed":
            k,ks=np.log(2),np.array([])
        else:
            k,ks=self.rates(cfg["modes"],cfg["multilag"])
        u=dt/self.h
        common=np.exp(-k*u)
        out=common*residual
        if len(ks):
            out+=((residual@self.basis)*(np.exp(-ks*u)-common))@self.basis.T
        return out

    def phase(self,q,day,cfg,unknown=None):
        if unknown=="midpoint":
            return np.full((len(q),1),(self.times[0]+self.times[-1])/2)
        if cfg["phase"]=="calendar" and unknown is None:
            return np.full((len(q),1),day)
        mu,_,a,b=self.clock(q)
        if cfg["integrate"]:
            pos=beta.ppf(np.arange(.1,1.,.2)[None,:],a[:,None],b[:,None])
        else:
            pos=mu[:,None]
        inferred=self.times[0]+(pos-.05)*self.span/.9
        if unknown=="rna" or cfg["phase"]=="rna":
            return inferred
        return day+.25*np.clip(inferred-day,-.5*self.h,.5*self.h)

    def advance(self,x,phase,dt,cfg):
        if not cfg["reference"]:
            return x.copy(),phase+dt
        before=self.reference(phase,cfg["smooth"])
        after=self.reference(phase+dt,cfg["smooth"])
        return after+self.memory(x-before,dt,cfg),phase+dt

    def path(self,x,schedule,cfg,unknown=None):
        state=x.copy()
        phase=self.phase(state,None if unknown else schedule[0],cfg,unknown)
        path=[]
        for i,dt in enumerate(np.diff(schedule)):
            if i and not cfg["carry"] and unknown is None:
                phase=self.phase(state,schedule[i],cfg)
            state,phase=self.advance(state,phase,dt,cfg)
            path.append(state)
        return path


def challenger(round_id,inc):
    changes=[
        dict(reference=True),dict(reference=True,decay="fixed"),dict(reference=True,decay="learned"),
        dict(phase="rna"),dict(phase="fused"),dict(phase="fused",integrate=True),
        dict(carry=True,phase="fused" if inc["phase"]=="calendar" else inc["phase"]),
        dict(decay="learned",modes=True),dict(decay="learned",multilag=True),dict(smooth=True),
    ]
    return {**inc,**changes[round_id-1]}
