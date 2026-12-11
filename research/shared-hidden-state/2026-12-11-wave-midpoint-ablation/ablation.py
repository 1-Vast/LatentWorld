"""Synthetic controls for isolating reference-arm supervision and weak KL."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
WIDTH = 12
STATE = 4


def sample(rng, n, prefix):
    sensitive = rng.normal(size=(n, 1))
    relevant = rng.normal(size=(n, 1))
    background = rng.normal(size=(n, 3))

    def measure(r, s, b):
        return np.hstack((r, .23*s, .3*r+.08*s, b*2, b*.7, b*.3))

    s1 = .65*sensitive + .30*relevant + .55*prefix * np.tanh(relevant)
    r1 = .82*relevant + .12*sensitive + .22*prefix
    b1 = background*.76
    x = measure(relevant, sensitive, background) + rng.normal(0,.04,(n,WIDTH))
    mid = measure(r1,s1,b1)
    ends = []
    for a in (0,1,2):
        r2 = .76*r1 + a*.23*s1 + (a==2)*.24*np.tanh(r1)
        s2 = .80*s1 + .08*a*r1
        ends.append(measure(r2,s2,b1*.76))
    return tuple(torch.from_numpy(v).float() for v in (x,mid,np.stack(ends,1),prefix))


def net(d_in, d_out, width=36):
    return nn.Sequential(nn.Linear(d_in,width),nn.Tanh(),nn.Linear(width,d_out))


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = net(WIDTH,STATE*2)
        self.velocity = net(STATE+3,STATE)
        self.decode = net(STATE,WIDTH)

    def state(self,x,noise=None):
        mean, logvar = self.encode(x).chunk(2,-1)
        logvar = logvar.clamp(-6.,3.)
        kl = .5*(mean.square()+logvar.exp()-logvar-1).mean()
        z = mean if noise is None else mean + noise*(.5*logvar).exp()
        return z,kl

    def step(self,z,a):
        hot = nn.functional.one_hot(a,3).to(z.dtype)
        for _ in range(2):
            z = z+.5*self.velocity(torch.cat((z,hot),-1))
        return z

    def branches(self,z):
        a=torch.arange(3).repeat(len(z))
        return self.decode(self.step(z.repeat_interleave(3,0),a)).reshape(-1,3,WIDTH)


def loss(a,b):
    return (a-b).square().mean()


def train(data,seed,beta,paired):
    x,mid,end,pre=data
    torch.manual_seed(seed)
    model=Flow()
    generator=torch.Generator().manual_seed(seed+2000)
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(650):
        idx=torch.randint(len(x),(80,),generator=generator)
        p=pre[idx,0].long()
        eps=torch.randn((len(idx),STATE),generator=generator)
        start,kl=model.state(x[idx],eps)
        cut=model.step(start,p)
        prediction=model.branches(cut)
        allowed=torch.ones((len(idx),3),dtype=torch.bool)
        allowed[:,2]=p==0
        actual=end[idx]
        fit=loss(prediction[allowed],actual[allowed])
        if paired:
            difference=prediction[:,1:]-prediction[:,:1]
            truth=actual[:,1:]-actual[:,:1]
            fit=.5*(fit+loss(difference[allowed[:,1:]],truth[allowed[:,1:]]))
        obj=.45*loss(model.decode(cut),mid[idx])+.55*fit+beta*kl
        opt.zero_grad()
        obj.backward()
        opt.step()
    return model


def train_direct(data,seed,observed=False,paired=False):
    x,mid,y,pre=data
    torch.manual_seed(seed)
    model=net(WIDTH*(2 if observed else 1)+5,WIDTH,48)
    rng=torch.Generator().manual_seed(seed+8000)
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)

    def predict(x, mid, prefix, a):
        parts=[x,nn.functional.one_hot(prefix[:,0].long(),2),nn.functional.one_hot(a,3)]
        if observed:
            parts.insert(1,mid)
        return model(torch.cat(parts,-1))

    for _ in range(650):
        i=torch.randint(len(x),(80,),generator=rng)
        if paired:
            a=torch.arange(3).repeat(len(i))
            rows=i.repeat_interleave(3)
            prediction=predict(x[rows],mid[rows],pre[rows],a).reshape(-1,3,WIDTH)
            actual=y[i]
            eligible=torch.ones((len(i),3),dtype=torch.bool)
            eligible[:,2]=pre[i,0]==0
            delta=prediction[:,1:]-prediction[:,:1]
            truth=actual[:,1:]-actual[:,:1]
            objective=.5*(loss(prediction[eligible],actual[eligible])+
                          loss(delta[eligible[:,1:]],truth[eligible[:,1:]]))
        else:
            a=torch.randint(3,(len(i),),generator=rng)
            a[(a==2)&(pre[i,0]==1)]=1
            objective=loss(predict(x[i],mid[i],pre[i],a),y[i,a])
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
    return predict


def read_scores(end,cut,true_end,true_cut):
    target=true_end[:,2]-true_end[:,0]
    pred=end[:,2]-end[:,0]
    # The first three observed coordinates measure the planted biological programs.
    gap=(pred-target)[:,:3]
    change=((end[:,2]-cut)-(true_end[:,2]-true_cut))[:,:3]
    centered=gap-gap.mean(0)
    return dict(change_rmse=float(change.square().mean().sqrt()),
                branch_rmse=float(gap.square().mean().sqrt()),
                centered_branch_rmse=float(centered.square().mean().sqrt()))


def run(seed, paired_direct_only=False):
    rng=np.random.default_rng(seed)
    train_data=sample(rng,960,rng.integers(0,2,(960,1)))
    x,mid,y,p=sample(rng,320,np.ones((320,1)))
    _, train_mid, train_end, train_pre=train_data
    eligible=train_pre[:,0]==0
    ref_change=(train_end[eligible,0]-train_mid[eligible]).mean(0)
    branch=(train_end[eligible,2]-train_end[eligible,0]).mean(0)
    common_end=train_mid.mean(0)+ref_change
    common=torch.stack([common_end,common_end,common_end+branch]).expand(len(x),-1,-1)
    results={"common":read_scores(common,train_mid.mean(0),y,mid)}
    methods=(True,) if paired_direct_only else (False,True)
    for paired in methods:
        for use_observation in (False,True):
            name="direct_measured" if use_observation else "direct_open"
            if paired:
                name+="_paired"
            results[name]=direct_scores(train_data,x,mid,y,p,seed,use_observation,paired)
    if paired_direct_only:
        return {k:v for k,v in results.items() if k.endswith("_paired")}
    for beta in (0.,.003):
        for paired in (False,True):
            name=f"beta{beta:g}_pair{int(paired)}"
            model=train(train_data, seed,beta,paired)
            with torch.no_grad():
                cached=model.step(model.state(x)[0],p[:,0].long())
                saved=torch.from_numpy(cached.numpy().copy())
                original=model.branches(cached)
                restored=model.branches(saved)
                assert torch.equal(restored,original)
                cut=model.decode(saved)
                swapped=saved.roll(1,0)
                restarted=model.state(mid)[0]
                results[name]={"open":read_scores(restored,cut,y,mid),
                               "swapped":read_scores(model.branches(swapped),model.decode(swapped),y,mid),
                               "measured":read_scores(model.branches(restarted),mid,y,mid)}
    return results


def direct_scores(train_data,x,mid,y,p,seed,use_observation,paired):
    direct=train_direct(train_data,seed,use_observation,paired)
    with torch.no_grad():
        output=torch.stack([direct(x,mid,p,torch.full((len(x),),a)) for a in range(3)],1)
    # The matching direct model's cut estimate is trained from the same prefix labels.
    if use_observation:
        cut_prediction=mid
    else:
        train_x,train_mid,_,train_pre=train_data
        eligible=train_pre[:,0]==0
        inputs=torch.cat((train_x[~eligible],torch.ones((sum(~eligible),1))),1)
        output_w=torch.linalg.lstsq(inputs,train_mid[~eligible]).solution
        cut_prediction=torch.cat((x,torch.ones((len(x),1))),1)@output_w
    return read_scores(output,cut_prediction,y,mid)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-direct-only", action="store_true")
    args=parser.parse_args()
    seeds=(211,479,811,1019,1297)
    destination=Path(__file__).with_name("synthetic_scores.json")
    if args.paired_direct_only:
        scores=json.loads(destination.read_text(encoding="utf-8"))
        for seed in seeds:
            scores[str(seed)].update(run(seed,paired_direct_only=True))
    else:
        scores={str(s):run(s) for s in seeds}
    destination.write_text(json.dumps(scores,indent=2)+"\n",encoding="utf-8")
