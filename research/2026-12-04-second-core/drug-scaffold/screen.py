"""Choose compounds from a prospective menu of held chemical scaffolds, with finite screening budgets."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from math import comb
import json
import numpy as np


def tanimoto(bits):
    f=bits.astype(float);g=f@f.T;s=f.sum(1)
    return g/np.maximum(s[:,None]+s[None,:]-g,1)


def ridge(K,V,y,alpha):
    m=y.mean(0);a=K-K.mean(0)-K.mean(1)[:,None]+K.mean()
    v=V-K.mean(0)-V.mean(1)[:,None]+K.mean()
    return m+v@np.linalg.solve(a+alpha*np.eye(len(a)),y-m)


def state_kernel(a,b):
    mu=a.mean(0);scale=np.maximum(a.std(0),.04);a=(a-mu)/scale;b=(b-mu)/scale
    aa=(a*a).mean(1);bb=(b*b).mean(1)
    r=np.maximum(0,aa[:,None]+aa-2*a@a.T/a.shape[1])
    q=np.maximum(0,bb[:,None]+aa-2*b@a.T/a.shape[1])
    return np.exp(-r/2),np.exp(-q/2)


def choice(y,p,b=3):
    if np.ptp(p)<1e-12:
        return random_menu(y,b)
    s=np.argsort(np.round(p,12),kind="stable");n=len(s);b=min(b,n)
    picked=y[s[:b]];return np.array([picked.min()-y.min(),picked.mean(),(picked<=-1).mean(),y[s[0]]-y.min()])


def random_menu(y,b=3):
    n=len(y);b=min(n,b);ys=np.sort(y)
    best=sum(ys[i]*comb(n-1-i,b-1)/comb(n,b) for i in range(n-b+1))
    return np.array([best-y.min(),y.mean(),(y<=-1).mean(),y.mean()-y.min()])


class Screen:
    def __init__(self,d):
        self.d=d;self.fp=tanimoto(d["fp"]);self.mo=tanimoto(d["mo"])
        a=d["rna0"];std=np.maximum(a.std(0),.05)
        self.cell=np.exp(-np.mean(((a[:,None,:]-a[None,:,:])/std)**2,axis=2)/2)
        self.models=["common chemistry","strong direct","predicted RNA","predicted RNA and structure",
                     "observed RNA","observed RNA and structure"]

    def predictions(self,tr,te,model,alpha,mix,change=None):
        d=self.d;K=(1-mix)*self.fp+mix*self.mo
        if model!="common chemistry":K=K*(.5+.5*self.cell)
        km=K[np.ix_(tr,tr)];vm=K[np.ix_(te,tr)];y=d["y"][tr]
        if model in ("common chemistry","strong direct"):return ridge(km,vm,y,alpha)
        delta=d["delta"][tr]
        if model.startswith("observed"):
            source=delta;new=d["delta"][te].copy()
        else:
            # Match the residual distribution seen by the readout to forecasted unseen-scaffold states.
            applied=ridge(km,vm,delta,1.)
            fold=d["fold"][tr]
            oof=np.empty_like(delta)
            for s in np.unique(fold):
                j=fold==s;i=~j
                oof[j]=ridge(km[np.ix_(i,i)],km[np.ix_(j,i)],delta[i],1.)
            source=oof;new=applied.copy()
        if isinstance(change,str) and change=="skip":new[:]=source.mean(0)
        if isinstance(change,np.ndarray):new=new[change]
        sk,sv=state_kernel(source,new)
        if model.endswith("and structure"):sk=(sk+km)/2;sv=(sv+vm)/2
        return ridge(sk,sv,y,alpha)

    def choose(self,tr,model,cell):
        d=self.d;grid=[(alpha,mix) for alpha in (.1,1.,10.,50.) for mix in (0.,.5,1.)]
        loss=np.zeros((len(grid),3));n=0
        for fold in np.unique(d["fold"][tr]):
            tu=tr[d["fold"][tr]!=fold];dv=tr[d["fold"][tr]==fold]
            for c in np.unique(d["cell"][dv]):
                ids=dv[d["cell"][dv]==c];n+=1
                for j,(alpha,mix) in enumerate(grid):
                    pred=self.predictions(tu,ids,model,alpha,mix)
                    s=choice(d["y"][ids],pred)
                    loss[j]+=[s[0],s[1],s[3]]
        return grid[min(range(len(grid)),key=lambda i:tuple(loss[i]/n))]

    def run(self):
        d=self.d;outs={};full={};trace={}
        for config in ("held scaffold","held scaffold and cell"):
            store=defaultdict(list);trace[config]={}
            for fold in np.unique(d["fold"]):
                for cell in np.unique(d["cell"]):
                    key=str(fold)+"/"+cell
                    train=(d["fold"]!=fold)&((d["cell"]!=cell) if config=="held scaffold and cell" else True)
                    tr=np.flatnonzero(train);te=np.flatnonzero((d["fold"]==fold)&(d["cell"]==cell));seq=np.arange(len(te))
                    assert not(set(d["scaffold"][tr])&set(d["scaffold"][te]))
                    y=d["y"][te];record={"uniform random":random_menu(y)};trace[config][key]={}
                    full[config+"/"+key+"/index"]=te
                    for model in self.models:
                        params=self.choose(tr,model,cell);trace[config][key][model]=params
                        def run(change=None):return self.predictions(tr,te,model,*params,change)
                        pr=run();record[model]=choice(y,pr);full[config+"/"+key+"/"+model]=pr
                        if model in ("predicted RNA and structure","observed RNA and structure"):
                            skipped=run("skip");swapped=np.stack([run(np.roll(seq,k)) for k in range(1,len(te))])
                            record[model+" skip"]=choice(y,skipped)
                            record[model+" swap"]=np.stack([choice(y,s) for s in swapped]).mean(0)
                            full[config+"/"+key+"/"+model+" skip"]=skipped;full[config+"/"+key+"/"+model+" swap"]=swapped
                    for k,v in record.items():store[k].append((fold,cell,v))
            outs[config]={k:dict(mean=np.stack([s for f,c,s in vals]).mean(0).tolist(),
                by_cell={c:np.stack([s for f,g,s in vals if g==c]).mean(0).tolist() for c in np.unique(d["cell"])},
                menus={str(f)+"/"+c:s.tolist() for f,c,s in vals}) for k,vals in store.items()}
        np.savez_compressed("screen-predictions.npz",**full)
        Path("screen-results.json").write_text(json.dumps(dict(metrics=["best of 3 regret","mean selected log2FC",
            "precision at 3 for ≥50% depletion","top-1 regret"],scores=outs,inner_choices=trace),indent=2))
        print({k:{n:round(v["mean"][0],5) for n,v in a.items()} for k,a in outs.items()})


if __name__=="__main__":Screen(dict(np.load("screen.npz"))).run()
