"""Develop on fixed human groups, then unlock the archived test groups separately."""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import sys

for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[2]
DATA=RESEARCH/"2026-12-02-staged-world/drug/development-input.npz"
SPLITS=RESEARCH/"2026-12-02-core-integration/architecture/test.json"
sys.path.insert(0,str(RESEARCH/"time-and-duration/2026-12-02-time-model"))
from model import Model, DEFAULT


@dataclass(frozen=True)
class Spec:
    rank:int=4
    scale:str="none"
    penalty:float=.05
    half_life:float=1.
    group_weight:bool=False
    time_weight:bool=False


def propose(inc,i):
    parent=Spec() if inc is None else inc
    change=[{},dict(rank=8),dict(rank=16),dict(scale="gene"),dict(penalty=.2),
            dict(scale="stage"),dict(half_life=.25),dict(group_weight=True),
            dict(time_weight=True),dict(half_life=4.)][i-1]
    return replace(parent,**change)


class Factor:
    def __init__(self,x,t,groups,spec):
        self.t=t
        self.half_life=spec.half_life*np.median(np.diff(t))
        self.penalty=spec.penalty
        w=np.ones(len(x))
        if spec.group_weight:
            _,idx,n=np.unique(groups,return_inverse=True,return_counts=True)
            w=1/n[idx]
        w=w/w.sum()
        self.mean=np.einsum("b,bsg->sg",w,x)
        d=x-self.mean
        scale=np.ones_like(self.mean)
        if spec.scale!="none":
            var=np.einsum("b,bsg->sg",w,d*d)
            scale=np.sqrt(var.mean(0,keepdims=True) if spec.scale=="gene" else var).clip(.05)
            scale=np.broadcast_to(scale,self.mean.shape)
        self.scale=scale
        tw=np.ones(len(t))
        if spec.time_weight:
            dt=np.diff(t)
            tw=np.r_[dt[0],dt[:-1]+dt[1:],dt[-1]]
            tw=tw/tw.mean()
        norm=(d/scale)*np.sqrt(tw)[None,:,None]*np.sqrt(w)[:,None,None]
        _,sv,vt=np.linalg.svd(norm.reshape(len(x),-1),full_matrices=False)
        k=min(spec.rank,int((sv>max(1e-10,sv[0]*1e-10)).sum()))
        modes=(sv[:k,None]*vt[:k]).reshape(k,*self.mean.shape).transpose(1,2,0)
        self.loading=modes*scale[:,:,None]/np.sqrt(tw)[:,None,None]

    def at(self,phase):
        q=np.clip(phase,self.t[0],self.t[-1])
        j=int(np.clip(np.searchsorted(self.t,q,side="right"),1,len(self.t)-1))
        f=(q-self.t[j-1])/(self.t[j]-self.t[j-1])
        return [(1-f)*a[j-1]+f*a[j] for a in (self.mean,self.loading,self.scale)]

    def initial(self,x,phase):
        m,l,s=self.at(phase)
        design=l/s[:,None]
        gram=design.T@design
        k=len(gram)
        if k:
            noise=max(1e-9,self.penalty*gram.trace()/k)
            z=np.linalg.solve(gram+noise*np.eye(k),design.T@((x-m)/s).T).T
        else:
            z=np.empty((len(x),0))
        return z,x-m-z@l.T

    def advance(self,z,residual,t,h):
        m,l,_=self.at(t+h)
        remain=residual*np.exp2(-h/self.half_life)
        return m+z@l.T+remain,remain

    def path(self,x,t,dt):
        z,r=self.initial(x,t)
        out=[]
        for h in dt:
            y,r=self.advance(z,r,t,h)
            t+=h
            out.append(y)
        return np.stack(out,axis=1)


def dataset(name,role):
    marks=json.loads(SPLITS.read_text())["splits"][name]
    key="cu_" if name=="Cuomo" else "je_"
    with np.load(DATA) as d:
        x=d[key+"mean"].astype(float)
        group=d[key+("experiment" if name=="Cuomo" else "donor")]
        t=np.array([0,24,48,72] if name=="Cuomo" else [264,720,1248],float)
        a,b=marks["train"],marks[role]
        return x[a],group[a],x[b],group[b],t,d["genes"]


def pairs(t):return [(i,j) for i in range(len(t)-1) for j in range(i+1,len(t))]


def scores(pred,x,t,group):
    ps=pairs(t)
    loss=np.sqrt(np.mean((pred-x[:,[j for _,j in ps]])**2,axis=-1))
    by=np.stack([loss[group==g].mean(0) for g in np.unique(group)])
    lag=np.array([j-i for i,j in ps])
    horizons=[float(by[:,lag==h].mean()) for h in np.unique(lag)]
    return dict(macro=float(np.mean(horizons)),horizon=horizons,groups=np.unique(group).tolist(),per_group=by.tolist())


def prior(train,t,genes):
    model=Model(train,t,genes)
    cfg=dict(DEFAULT,reference=True,decay="learned",modes=True,carry=True)
    return lambda x,i,j:model.advance(x,np.full((len(x),1),t[i]),t[j]-t[i],cfg)[0]


def predict(x,t,read):
    return np.stack([read(x[:,i],i,j) for i,j in pairs(t)],axis=1)


def ridge(train,x,t,alpha,delta):
    def forecast(q,i,j):
        u=train[:,i]
        scale=np.maximum(u.std(0),.05)*np.sqrt(u.shape[-1])
        z=(u-u.mean(0))/scale
        target=train[:,j]-u if delta else train[:,j]
        co=np.linalg.solve(z@z.T+alpha*np.eye(len(z)),target-target.mean(0))
        y=target.mean(0)+(q-u.mean(0))/scale@z.T@co
        return y+q if delta else y
    return predict(x,t,forecast)


def evaluate(spec,train,tg,x,group,t,old):
    if spec is None:
        result=predict(x,t,old)
    else:
        m=Factor(train,t,tg,spec)
        result=predict(x,t,lambda q,i,j:m.path(q,t[i],np.diff(t[i:j+1]))[:,-1])
    return scores(result,x,t,group),result


def save(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")


def develop():
    data={}
    denom={}
    choices={}
    for name in ("Cuomo","Jerber"):
        train,tg,x,g,t,genes=dataset(name,"dev")
        data[name]=(train,tg,x,g,t,prior(train,t,genes))
        denom[name]=scores(predict(x,t,lambda q,i,j:q),x,t,g)["macro"]
        choices[name]={}
        for label,delta in (("level",False),("delta",True)):
            alphas=(.01,.03,.1,.3,1.,3.,10.)
            choices[name][label]=min(alphas,key=lambda a:scores(ridge(train,x,t,a,delta),x,t,g)["macro"])
    def score(spec):
        s={k:evaluate(spec,*v)[0]["macro"] for k,v in data.items()}
        return float(np.mean([s[k]/denom[k] for k in s])),s
    inc=None
    best,initial=score(None)
    rounds=[]
    for i in range(1,11):
        candidate=propose(inc,i)
        value,raw=score(candidate)
        keep=value < best*.998
        rounds.append(dict(round=i,parent=asdict(inc) if inc else None,candidate=asdict(candidate),
                           before=best,dev=value,accept=keep,scores=raw))
        if keep:inc,best=candidate,value
    save("development.json",dict(initial=initial,rounds=rounds,chosen=asdict(inc) if inc else None,
                                 ridge=choices,denom=denom,protocol_sha256=hashlib.sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()))
    print([(r["round"],round(r["dev"],5),r["accept"]) for r in rounds],flush=True)


def test():
    dev=json.loads((HERE/"development.json").read_text())
    assert dev["protocol_sha256"]==hashlib.sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()
    spec=Spec(**dev["chosen"]) if dev["chosen"] else None
    result={}; outputs={}
    for name in ("Cuomo","Jerber"):
        train,tg,x,g,t,genes=dataset(name,"test")
        old=prior(train,t,genes)
        models={"prior":predict(x,t,old),"persistence":predict(x,t,lambda q,i,j:q),
                "stage_mean":predict(x,t,lambda q,i,j:np.tile(train[:,j].mean(0),(len(q),1)))}
        for key,delta in (("level",False),("delta",True)):
            models[key]=ridge(train,x,t,dev["ridge"][name][key],delta)
        for row in dev["rounds"]:
            s=Spec(**row["candidate"])
            _,models["r"+str(row["round"])]=evaluate(s,train,tg,x,g,t,old)
        _,models["chosen"]=evaluate(spec,train,tg,x,g,t,old)
        if spec:
            m=Factor(train,t,tg,spec)
            perm=np.random.default_rng(707)
            broken=train.copy()
            for i in range(1,len(t)):broken[:,i]=train[perm.permutation(len(train)),i]
            _,models["broken_history"]=evaluate(spec,broken,tg,x,g,t,old)
            swap=np.roll(np.arange(len(x)),1)
            models["swap_origin"]=predict(x[swap],t,lambda q,i,j:m.path(q,t[i],np.diff(t[i:j+1]))[:,-1])
            def restart(q,i,j):
                for k in range(i,j): q=m.path(q,t[k],[t[k+1]-t[k]])[:,-1]
                return q
            models["reencode"]=predict(x,t,restart)
            def hidden(q,i,j):
                loc=((q[:,None]-m.mean)**2).mean(-1).argmin(1)
                return np.concatenate([m.path(v[None],t[k],[t[j]-t[i]])[:,-1] for v,k in zip(q,loc)])
            models["unknown_nearest"]=predict(x,t,hidden)
            direct=predict(x,t,lambda q,i,j:m.path(q,t[i],[t[j]-t[i]])[:,-1])
            zero=m.path(x[:,0],t[0],[0])[:,0]
            assert np.max(abs(direct-models["chosen"]))<1e-10 and np.max(abs(zero-x[:,0]))<1e-10
        result[name]={k:scores(v,x,t,g) for k,v in models.items()}
        for k,v in models.items():outputs[name+"_"+k]=v
        print(name,{k:round(v["macro"],6) for k,v in result[name].items() if not k.startswith("r")})
    np.savez_compressed(HERE/"predictions.npz",**outputs)
    save("test.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["develop","test"])
    if parser.parse_args().stage=="develop":develop()
    else:test()
