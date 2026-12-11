"""Matched reference supervision on public sequence and recovery rectangles."""
from dataclasses import dataclass
from hashlib import md5, sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import json
import sys
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path[:0] = [str(RESEARCH / "time-and-dynamics/2026-12-11-held-recovery-generator"),
                str(RESEARCH / "multistep-intervention/2026-12-03-follow50/external")]
from rectangles import PREFIXES, read_assay
from generator import direct_input, make_data, update_input
from functional import first

URL = "https://ndownloader.figshare.com/files/27418406"
MD5 = "eccb3286c931a928f33821b09eabd9fc"
torch.set_num_threads(1)


def delta(y):
    return y.reshape(-1, 2, 2, *y.shape[1:])[:, :, 1] - y.reshape(-1, 2, 2, *y.shape[1:])[:, :, 0]


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Parameter(.08 * torch.randn(3, 2, 2))
        self.bias = nn.Parameter(.08 * torch.randn(3, 2))
        self.logvar = nn.Parameter(torch.full((2,), -5.))

    def advance(self, state, action, days):
        matrix = self.linear[action]
        offset = self.bias[action]
        h = days[:, None] / 40
        for _ in range(4):
            slope = (matrix @ state.unsqueeze(-1)).squeeze(-1) + offset
            state_half = state + h * slope / 2
            state = state + h * ((matrix @ state_half.unsqueeze(-1)).squeeze(-1) + offset)
        return state

    def cut(self, prefixes):
        active, rest, action = prefixes.T
        state = self.advance(torch.zeros(len(prefixes),2), action, active)
        return self.advance(state, torch.full_like(action,2), rest)

    def branch(self, cut, routes):
        i, active, rest, action = routes.T
        state = self.advance(cut[i], action, active)
        return self.advance(state, torch.full_like(action,2), rest)[:,0]


def fit_field(p, r, y, early, early_use, beta, paired):
    torch.manual_seed(3613)
    model = Field()
    optim = torch.optim.Adam(model.parameters(),lr=.025)
    noise = torch.Generator().manual_seed(784)
    for step in range(280):
        cut = model.cut(p)
        logvar = model.logvar.clamp(-9.,1.)
        noise_cut = cut + torch.randn(cut.shape,generator=noise) * (.5 * logvar).exp()
        yhat = model.branch(noise_cut,r)
        mse = (yhat-y).square().mean()
        if paired:
            mse = .5*(mse+(delta(yhat)-delta(y)).square().mean())
        kl = .5*(cut[early_use].square()+logvar.exp()-logvar-1).mean()
        objective = (cut[early_use,0]-early[early_use]).square().mean()+mse+beta*kl
        optim.zero_grad()
        objective.backward()
        optim.step()
    return model


def direct_fit(x,y,paired):
    center=x.mean(0)
    x0=x-center
    target=y-y.mean()
    if paired:
        x0=np.concatenate([x0,np.sqrt(2)*delta(x0).reshape(-1,x.shape[1])])
        target=np.concatenate([target,np.sqrt(2)*delta(target).ravel()])
    w=np.linalg.solve(x0.T@x0+np.eye(x.shape[1]),x0.T@target)
    return lambda z:y.mean()+(z-center)@w


def mse(y, pred, change, estimated_change):
    e = delta(y-pred)
    return dict(endpoint=float(np.mean((y-pred)**2)),change=float(np.mean((change-estimated_change)**2)),
                branch=float(np.mean(e**2)),double=float(np.mean((e[:,1]-e[:,0])**2)))


@dataclass
class Panel:
    prefix: np.ndarray
    cut: np.ndarray
    route: np.ndarray
    target: np.ndarray

    def validate(self):
        assert (self.prefix.shape,self.route.shape)==((18,3),(432,4))
        blocks=self.route.reshape(-1,4,4)
        assert np.array_equal(blocks[:,:,3],np.tile([0,1,0,1],(108,1)))
        assert np.all(blocks[:,:1,1:3]==blocks[:,:,1:3])
        assert np.all(blocks[:,0,0]==blocks[:,1,0]) and np.all(blocks[:,2,0]==blocks[:,3,0])
        assert np.all(blocks[:,0,0]+1==blocks[:,2,0])


def evaluate(q):
    q.validate()
    p=torch.tensor(q.prefix)
    early=torch.tensor(q.cut,dtype=torch.float32)
    routes=torch.tensor(q.route)
    y=torch.tensor(q.target,dtype=torch.float32)
    direct=direct_input(q.prefix,q.route)
    prefix_x=np.array([first(t,r,"AB"[a]) for t,r,a in q.prefix])
    records=[]
    for clock,recovery in product(PREFIXES,(0,2,5,10)):
        same=(q.prefix[:,:2]==clock).all(1)
        stage=same[q.route[:,0]]
        train=~stage & (q.route[:,2]!=recovery)
        test=stage & (q.route[:,2]==recovery)
        assert (train.sum(),test.sum(),(~same).sum())==(288,12,16)
        target=q.target[test]
        evaluation_routes=q.route[test]
        indices=evaluation_routes[:,0]
        change=target-q.cut[indices]
        score={}
        direct_cut=direct_fit(prefix_x[~same],q.cut[~same],False)(prefix_x[indices])
        features_with_cut=update_input(direct,q.route,q.cut)
        for paired in (False,True):
            key=f"pair{int(paired)}"
            for label,feature,cut in (("direct_open",direct,direct_cut),
                                      ("direct_measured",features_with_cut,q.cut[indices])):
                predicted=direct_fit(feature[train],q.target[train],paired)(feature[test])
                score[f"{label}_{key}"]=mse(target,predicted,change,predicted-cut)
            for beta in (0.,.003):
                model=fit_field(p,routes[train],y[train],early,~same,beta,paired)
                with torch.no_grad():
                    state=model.cut(p)
                    cached=state.clone()
                    assert torch.equal(model.branch(state,routes[test]),model.branch(cached,routes[test]))
                    observed=state.clone()
                    observed[same,0]=early[same]
                    other=state.reshape(-1,2,2).flip(1).reshape(-1,2)
                    for budget,value in (("open",cached),("measured",observed),("swap",other)):
                        predicted=model.branch(value,routes[test]).numpy()
                        score[f"flow_b{beta:g}_{key}_{budget}"]=mse(target,predicted,change,
                                                                   predicted-value[indices,0].numpy())
        # The effect of choosing B versus A is shared across histories.
        # Estimate it from all valid training endpoints at the same active time.
        reshaped=q.target[train].reshape(-1,2,2)
        durations=q.route[train].reshape(-1,4,4)[:,0,1]
        mean=np.stack([reshaped[durations==a].mean((0,1)) for a in (1,2,3)])
        endpoint=np.repeat(mean,2,axis=0).ravel()
        score["common"]=mse(target,endpoint,change,endpoint-direct_cut)
        records.append(dict(clock=clock,recovery=recovery,metrics=score))
    scores={method:{k:float(np.sqrt(np.mean([r["metrics"][method][k] for r in records])))
                    for k in ("endpoint","change","branch","double")} for method in records[0]["metrics"]}
    return {"aggregate_rmse":scores,"folds":records}


if __name__=="__main__":
    with urlopen(URL,timeout=40) as response:
        source=response.read(100_000)
    if md5(source).hexdigest()!=MD5:
        raise ValueError("Source file differs from the author archive")
    panel=Panel(*make_data(*read_assay(BytesIO(source))))
    result=evaluate(panel)
    result["source_sha256"]=sha256(source).hexdigest()
    destination=HERE/"ctg_scores.json"
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
