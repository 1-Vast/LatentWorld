"""Isolate weak KL on measured RNA without introducing unobserved branches."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

from ablation import net


HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/"multistep-intervention/2026-12-02-staged-world/drug/development-input.npz"


class NaturalFlow(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encoder=net(d,8)
        self.field=net(4,4)
        self.read=net(4,d)

    def state(self,x):
        mean,q=self.encoder(x).chunk(2,-1)
        return mean,q.clamp(-8,2)

    def step(self,z):
        for _ in range(2):
            z=z+.5*self.field(z)
        return z


def fit(train,beta,seed):
    torch.manual_seed(seed)
    model=NaturalFlow(train.shape[-1])
    generator=torch.Generator().manual_seed(seed+503)
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(400):
        i=torch.randint(len(train),(32,),generator=generator)
        mean,q=model.state(train[i,0])
        z=mean+torch.randn(mean.shape,generator=generator)*(.5*q).exp()
        cut=model.step(z)
        first=model.read(cut)
        final=model.read(model.step(cut))
        mse=.5*((first-train[i,1]).square().mean()+(final-train[i,2]).square().mean())
        kl=.5*(mean.square()+q.exp()-q-1).mean()
        opt.zero_grad()
        (mse+beta*kl).backward()
        opt.step()
    return model


def score(early,late,truth,pools):
    em=(late-early-(truth[:,2]-truth[:,1]))**2
    end=(late-truth[:,2])**2
    functions=(em,end)
    by={str(p):[float(v[pools==p].mean()) for v in functions] for p in np.unique(pools)}
    return {"change_rmse":float(np.sqrt(np.mean([x[0] for x in by.values()]))),
            "endpoint_rmse":float(np.sqrt(np.mean([x[1] for x in by.values()]))),
            "pools":{p:dict(change_rmse=float(np.sqrt(a)),endpoint_rmse=float(np.sqrt(b))) for p,(a,b) in by.items()}}


def ridge(train,x,observed=False):
    start=np.concatenate([train[:,0],train[:,1]],axis=1) if observed else train[:,0]
    test=np.concatenate([x[:,0],x[:,1]],axis=1) if observed else x[:,0]
    center=start.mean(0)
    target=train[:,2]-train[:,1]
    xm=start-center
    ym=target-target.mean(0)
    w=np.linalg.solve(xm.T@xm+10*np.eye(xm.shape[1]),xm.T@ym)
    return (test-center)@w+target.mean(0)


def main():
    with np.load(SOURCE,allow_pickle=False) as f:
        x=f["cu_mean"][:,1:]
        valid=(f["cu_cells"][:,1:]>=10).all(1)&np.isfinite(x).all((1,2))
        test=valid&(f["cu_split"]=="test")
        train=valid&(f["cu_split"]=="train")&~np.isin(f["cu_donor"],f["cu_donor"][test])
        pools=f["cu_experiment"][test]
        assert not (set(f["cu_experiment"][train])&set(pools))
        assert not (set(f["cu_donor"][train])&set(f["cu_donor"][test]))
    center=x[train].mean((0,1))
    scale=np.maximum(x[train].std((0,1)),.05)
    xn=(x-center)/scale
    tr=torch.tensor(xn[train],dtype=torch.float32)
    te=torch.tensor(xn[test],dtype=torch.float32)
    swap=np.arange(len(te))
    for p in np.unique(pools):
        i=np.flatnonzero(pools==p)
        assert len(i)>1
        swap[i]=np.roll(i,1)
    comparisons={}
    for method,observed in (("direct_open",False),("direct_measured",True)):
        change=ridge(xn[train],xn[test],observed)*scale
        comparisons[method]=score(x[test,1],x[test,1]+change,x[test],pools)
    average=(x[train,2]-x[train,1]).mean(0)
    comparisons["mean_change"]=score(x[test,1],x[test,1]+average,x[test],pools)
    # A direct change head provides no endpoint estimate without a cut forecast.
    for s in comparisons.values():
        s.pop("endpoint_rmse")
        for t in s["pools"].values():
            t.pop("endpoint_rmse")
    records=[]
    for seed in (211,479,811,1019,1297):
        for beta in (0.,.003):
            model=fit(tr,beta,seed)
            with torch.no_grad():
                z=model.state(te[:,0])[0]
                cut=model.step(z)
                measured=model.state(te[:,1])[0]
                cached=cut.clone()
                assert torch.equal(model.read(model.step(cut)),model.read(model.step(cached)))
                altered=z+(cut-z)[swap]
                for setting,middle in (("open",cached),("measured",measured),("swap",altered)):
                    e=x[test,1] if setting=="measured" else model.read(middle).numpy()*scale+center
                    y=model.read(model.step(middle)).numpy()*scale+center
                    records.append({"seed":seed,"beta":beta,"mode":setting,**score(e,y,x[test],pools)})
    raw={"source_sha256":sha256(SOURCE.read_bytes()).hexdigest(),"train_rows":int(train.sum()),
         "test_rows":int(test.sum()),"pools":np.unique(pools).tolist(),"scores":records,"baselines":comparisons}
    (HERE/"rna_kl_scores.json").write_text(json.dumps(raw,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
