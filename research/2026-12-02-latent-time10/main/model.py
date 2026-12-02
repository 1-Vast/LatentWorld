"""RNA-only stage posterior and a reusable latent population transition on a measured grid."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    rank: int = 6
    tail: float = 0.
    phase: bool = False
    clock_cov: float = 0.
    carry: float = .45
    local: float = .15
    shared_horizon: float = 0.
    decode_gain: float = 0.
    radius: float = 0.
    predictive: float = 0.


ROUNDS = (("tail", .85), ("phase", True), ("clock_cov", .7),
          ("carry", .86), ("local", .7), ("shared_horizon", .45),
          ("rank", 15), ("decode_gain", .7), ("radius", .7), ("predictive", .6))


def ridge(x,y,w,lam):
    weights=w/w.sum()
    cov=x.T@(weights[:,None]*x)
    return np.linalg.solve(cov+max(1e-12,lam*np.trace(cov))*np.eye(len(cov)),x.T@(weights[:,None]*y))


class World:
    def __init__(self,c,arrays):
        self.c,self.a=c,arrays

    def encode(self,x,stage):
        a=self.a
        residual=x-a["reference"][stage]
        if self.c.phase:
            tangent=a["tangent"][stage]
            phase=12*np.tanh((residual@tangent)/max(1e-12,tangent@tangent)/12.)
            residual=residual-phase[:,None]*tangent
        z=residual@a["basis"]
        tail=residual-z@a["basis"].T
        if self.c.phase:
            z=np.column_stack((z,phase*float(a["phase_unit"])))
        return (z,tail,stage)

    def probabilities(self,x,origins):
        a=self.a
        centered=(x[:,None]-a["clock_reference"][origins])/a["clock_scale"]
        gram=np.einsum("nsg,gh,nsh->ns",centered,a["clock_metric"],centered)
        logp=-gram/(2*x.shape[1]*a["temperature"])
        prob=np.exp(logp-logp.max(1,keepdims=True))
        return prob/prob.sum(1,keepdims=True)

    def initial_state(self,x,genes,planned_hours=(24.,24.)):
        x=np.asarray(x,float)
        if x.ndim!=2 or not np.array_equal(genes,self.a["genes"]) or x.shape[1]!=len(genes) or not np.isfinite(x).all():
            raise ValueError("Expected finite RNA populations in the training feature order")
        if not planned_hours or any(h not in (24.,48.) for h in planned_hours):
            raise ValueError("Only measured 24/48 hour moves are fitted")
        n=int(sum(planned_hours)/24)
        if n>=len(self.a["times"]):
            raise ValueError("No supported calendar path")
        origins=np.arange(len(self.a["times"])-n)
        return self.probabilities(x,origins),tuple(self.encode(x,int(k)) for k in origins)

    def step(self,state,hours):
        z,tail,s=state
        if hours not in (24.,48.) or s+int(hours/24)>=len(self.a["times"]):
            raise ValueError("Elapsed hours fall outside the fitted calendar")
        h=int(hours/24)
        return (z@self.a["map"+str(h)][s],tail*self.c.tail**h,s+h)

    def decode(self,state,*,radius=None):
        z,tail,s=state
        a,c=self.a,self.c
        head=z[:,:c.rank]
        residual=head@a["basis"].T+tail
        if c.decode_gain:
            residual=residual+c.decode_gain*(head@a["decoder"][s])
        if c.phase:
            residual=residual+(z[:,-1:]/a["phase_unit"])*a["tangent"][s]
        x=a["reference"][s]+residual
        factor=c.radius if radius is None else radius
        if factor:
            norm=x-x.mean(1,keepdims=True)
            norm=norm/np.maximum(norm.std(1,keepdims=True),1e-8)
            x=(1-factor)*x+factor*norm
        return x

    def readout(self,states,prob):
        return np.einsum("ns,sng->ng",prob,np.stack([self.decode(st) for st in states]))

    def rollout(self,x,genes,intervals=(24.,24.)):
        prob,states=self.initial_state(x,genes,intervals)
        out=[]
        for dt in intervals:
            states=tuple(self.step(s,dt) for s in states)
            out.append(self.readout(states,prob))
        return np.stack(out,1),prob

    def save(self,path):
        np.savez_compressed(path,config=json.dumps(asdict(self.c)),**self.a)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            return cls(Config(**json.loads(str(d["config"]))),{k:d[k] for k in d if k!="config"})


def fit(x,group,genes,c,clock):
    # Each experiment contributes the same total weight.
    w=np.array([1./np.sum(group==g) for g in group]); w/=w.sum()
    ref=np.einsum("n,nsg->sg",w,x)
    tangent=np.gradient(ref,clock.times,axis=0)
    residual=x-ref
    orth=residual.copy()
    if c.phase:
        dot=np.einsum("nsg,sg->ns",residual,tangent)
        hours=12*np.tanh(dot/np.maximum((tangent**2).sum(1),1e-12)/12)
        orth-=hours[:,:,None]*tangent
    cov=np.einsum("n,nsg,nsh->gh",w,orth,orth)/x.shape[1]
    if c.predictive:
        lag=np.einsum("n,nsg,nsh->gh",w,orth[:,:-1],orth[:,1:])/(x.shape[1]-1)
        predictive=lag@lag.T+lag.T@lag
        cov=(1-c.predictive)*cov+c.predictive*predictive*(np.trace(cov)/max(np.trace(predictive),1e-12))
    basis=np.linalg.eigh(cov)[1][:,-c.rank:][:,::-1]
    rv=(x-clock.reference)/clock.scale
    within=np.einsum("n,nsg,nsh->gh",w,rv,rv)/x.shape[1]
    metric=np.eye(x.shape[-1])
    if c.clock_cov:
        shrink=within/max(1e-12,np.trace(within)/len(within))
        metric=np.linalg.inv((1-c.clock_cov)*metric+c.clock_cov*shrink)
        metric=metric*(len(metric)/np.trace(metric))
    a=dict(reference=ref,tangent=tangent,phase_unit=float(np.mean(np.linalg.norm(tangent,axis=1))),
           genes=np.asarray(genes),times=clock.times,basis=basis,clock_metric=metric,
           clock_reference=clock.reference,clock_scale=clock.scale,temperature=clock.temperature)
    world=World(c,a)
    features=[world.encode(x[:,s],s) for s in range(x.shape[1])]
    z=[state[0] for state in features]
    a["decoder"]=np.stack([ridge(zi[:,:c.rank],tail,w,.12) for zi,tail,_ in features])
    # Pool observed residual velocities. Horizon-specific priors have consistent units per 24 hours.
    def examples(h,s):
        return z[s],(z[s+h]-c.carry**h*z[s])/h
    def pooled(h):
        pairs=[examples(h,s) for s in range(x.shape[1]-h)]
        xx,yy=(np.concatenate(v,axis=0) for v in zip(*pairs))
        return ridge(xx,yy,np.tile(w,len(pairs)),.15)
    pool={h:pooled(h) for h in (1,2)}
    for h in (1,2):
        shared=(1-c.shared_horizon)*pool[h]+c.shared_horizon*pool[3-h]
        maps=[]
        for s in range(x.shape[1]-h):
            xx,yy=examples(h,s)
            slope=(1-c.local)*shared+c.local*ridge(xx,yy,w,.15)
            maps.append(c.carry**h*np.eye(z[s].shape[1])+h*slope)
        a["map"+str(h)]=np.stack(maps)
    return world


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("weights","input","out"):p.add_argument("--"+opt,type=Path,required=True)
    args=p.parse_args()
    world=World.load(args.weights)
    with np.load(args.input,allow_pickle=False) as src:
        prediction,posterior=world.rollout(src["source"],src["genes"])
    np.savez_compressed(args.out,prediction=prediction,origin_probability=posterior,genes=world.a["genes"])
