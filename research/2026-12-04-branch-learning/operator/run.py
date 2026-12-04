"""Frozen GSE100521 operator comparison; save predictions and weights on the training host."""
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SRC = Path('/root/autodl-tmp/lcw_world_release_20261204_verify/code')
DATA = Path('/root/autodl-tmp/lcw_three_tests_20261202a/donors.npz')
sys.path.insert(0, str(SRC))
from src.world.transition import ProgramAnchoredTransition

ACTIONS = ['IL4', 'IL10', 'MP', 'AZM']
PAIRS = list(combinations(range(4), 2))
D, R = 64, 4
SEEDS = (4301, 4302)
STEPS = 80
METHODS = ('common', 'cohort', 'ridge', 'native', 'mlp', 'lowrank', 'frozen', 'controller_mlp', 'controller_attn')


class Contrast(nn.Module):
    """State-action interaction; remove any adjustment common across source states."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'native':
            self.op = ProgramAnchoredTransition(SimpleNamespace(
                latent=D, groups=D, action_dim=4, width=4, neighbors=1,
                anchor_programs=True, spatial_effect=False))
        elif kind == 'mlp':
            self.mlp = nn.Sequential(nn.Linear(D+4, R, bias=False), nn.SiLU(), nn.Linear(R, D, bias=False))
            nn.init.zeros_(self.mlp[-1].weight)
        else:
            self.v = nn.Linear(D, R, bias=False)
            self.u = nn.Linear(R, D, bias=False)
            self.action = nn.Linear(4, R, bias=False)
            nn.init.zeros_(self.u.weight)
            if kind == 'frozen':
                self.v.requires_grad_(False)
            if kind == 'controller_mlp':
                self.control = nn.Sequential(nn.Linear(2*R, 6), nn.Tanh(), nn.Linear(6, R))
            if kind == 'controller_attn':
                self.control = nn.MultiheadAttention(R, 1, batch_first=True, dropout=0)

    def gate(self, q, a):
        if self.kind == 'controller_mlp':
            return self.control(torch.cat((q, a), -1))
        tokens = torch.stack((q, a), dim=1)
        return self.control(tokens[:, :1], tokens, tokens, need_weights=False)[0][:, 0]

    def forward(self, x):
        batch = len(x)
        z = x[:, None].expand(-1, 4, -1).reshape(-1, D)
        a = torch.eye(4, device=x.device).repeat(batch, 1)
        zero = torch.zeros_like(z)
        null = torch.zeros_like(a)
        if self.kind == 'native':
            def effect(s):
                valid = torch.ones(len(s), 1, dtype=torch.bool, device=s.device)
                out = self.op(s[:, None], valid, a[:, None], null[:, None], source_kind='contemporaneous_control',
                              elapsed_hours=z.new_full((len(s),), 24), event=torch.ones(len(s), dtype=torch.long))
                return out['delta_self'][:, 0]
            result = effect(z) - effect(zero)
        elif self.kind == 'mlp':
            def f(s, token):
                return self.mlp(torch.cat((s, token), -1))
            result = f(z, a)-f(z, null)-f(zero, a)+f(zero, null)
        else:
            q, token = torch.tanh(self.v(z)), self.action(a)
            if self.kind.startswith('controller'):
                token = token + self.gate(q, token) - self.gate(q, torch.zeros_like(token))
            result = self.u(q * token)
        return result.reshape(batch, 4, D)


def differences(x):
    return torch.stack([x[:, i]-x[:, j] for i, j in PAIRS], dim=1)


def fitted_mean(y, mask):
    return (y*mask[:,:,None]).sum(0)/mask.sum(0)[:,None]


def fit_predict(x, y, mask, xt, cls, clst, kind, seed, weightfile, within=False):
    mean = fitted_mean(y, mask)
    if kind == 'common':
        return mean.expand(len(xt), -1, -1).clone(), 0, 0
    if kind == 'cohort':
        preds = []
        for c in clst:
            sel = cls == c
            p = mean.clone()
            for a in range(4):
                use = sel & mask[:,a]
                if use.any():
                    p[a] = y[use,a].mean(0)
            preds.append(p)
        return torch.stack(preds), 0, 0
    if kind == 'ridge':
        ans = []
        for a in range(4):
            use = mask[:,a]
            xm, ym = x[use].mean(0), y[use,a].mean(0)
            v, w = x[use]-xm, y[use,a]-ym
            kernel = v @ v.T/D
            pred = ((xt-xm) @ v.T/D) @ torch.linalg.solve(kernel+torch.eye(len(v)), w)+ym
            ans.append(pred)
        return torch.stack(ans, 1), 0, 0
    torch.manual_seed(seed)
    net = Contrast(kind)
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.01)
    available = torch.stack([mask[:,i]&mask[:,j] for i,j in PAIRS],1)
    ii, jj = torch.triu_indices(len(x),len(x),1)
    compared = available[ii] & available[jj]
    if within:
        compared = compared & (cls[ii]==cls[jj])[:,None]
    for _ in range(STEPS):
        p = mean + net(x)
        error = p-y
        b = differences(error)
        loss = error[mask].square().mean() + .5*b[available].square().mean()
        if compared.any():
            loss = loss + .5*(b[ii]-b[jj])[compared].square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = mean + net(xt)
    torch.save(net.state_dict(), weightfile)
    named = [(n,p) for n,p in net.named_parameters() if p.requires_grad]
    return p, sum(p.numel() for n,p in named), sum(p.numel() for n,p in named if p.grad is not None and torch.count_nonzero(p.grad))


def donor_arms(keep, n):
    mask = np.ones((n,4),bool)
    if keep < 4:
        # Donors share at least one complete drug pair even at 50% coverage.
        for j in range(n):
            arms = [(j//2+k+j%2) % 4 for k in range(keep)]
            mask[j] = False
            mask[j,arms] = True
    return torch.from_numpy(mask)


def scores(p, target):
    err = p-target
    pair_error = differences(err)
    across = pair_error[[0,2]] - pair_error[[1,3]]
    return dict(endpoint=err.square().mean(-1).sqrt().mean(1).numpy(),
                branch=pair_error.square().mean(-1).sqrt().mean(1).numpy(),
                heterogeneity=across.square().mean(-1).sqrt().mean(1).numpy())


def main(within=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    d=np.load(DATA)
    names=np.unique(d['donor'])
    cohort=np.array([int(s.startswith('C')) for s in names])
    def table(a):
        return np.stack([d['x'][(d['donor']==n)&(d['action']==a)][0] for n in names])
    source, y = table('No Tx'), np.stack([table(a) for a in ACTIONS], axis=1)
    folds=(np.array([int(s[1:]) for s in names])-1)%3
    out={}
    meta = {}
    (ROOT/'weights').mkdir(exist_ok=True)
    for f in range(3):
        test = np.flatnonzero(folds==f)
        assert cohort[test].tolist() == [1,1,0,0]
        avail = [list(np.flatnonzero((folds!=f)&(cohort==c))) for c in (1,0)]
        order = np.array([v for row in zip(*avail) for v in row])
        panel=np.argsort(-source[order[:2]].mean(0), kind='stable')[:D]
        for n, keep in ([(8,4)] if within else [(2,4),(4,4),(8,4),(8,3),(8,2)]):
            train=order[:n]
            mask=donor_arms(keep,n)
            assert (mask.sum(0)>0).all()
            x=torch.from_numpy(source[:,panel].copy())
            yt=torch.from_numpy(y[:,:,panel].copy())
            residual=yt-x[:,None]
            center=x[train].mean(0)
            scale=(x[train]-center).square().mean().sqrt().clamp_min(.1)
            xx=(x-center)/scale
            key=f'f{f}_n{n}_a{keep}'
            out[key+'_truth']=yt[test].numpy()
            out[key+'_panel']=panel
            out[key+'_train']=train
            out[key+'_test']=test
            out[key+'_mask']=mask.numpy()
            out[key+'_source']=x[test].numpy()
            for seed in SEEDS:
                for method in (('mlp','native','lowrank') if within else METHODS):
                    xt = xx[test]
                    # All four holdout donors appear as recipients and same-cohort swapped donors.
                    if method in ('cohort','common','ridge') and seed==SEEDS[1]:
                        prev=f'{key}_{method}_{SEEDS[0]}'
                        for suff in ('','_swap'):
                            out[f'{key}_{method}_{seed}'+suff]=out[prev+suff]
                        continue
                    suffix = '_within' if within else ''
                    pred, nparam, ngrad=fit_predict(xx[train],residual[train],mask,xt,torch.from_numpy(cohort[train]),
                                     cohort[test],method,seed,ROOT/'weights'/f'{key}_{method}_{seed}{suffix}.pt',within)
                    pred=pred.detach()
                    meta[method]={'trainable':nparam,'last_step_nonzero_grad_tensor_elements':ngrad}
                    out[f'{key}_{method}_{seed}']=(x[test,None]+pred).numpy()
                    swapped=pred[[1,0,3,2]]
                    out[f'{key}_{method}_{seed}_swap']=(x[test,None]+swapped).numpy()
            print(key,flush=True)
    out['names']=names
    prefix = 'within_' if within else ''
    np.savez_compressed(ROOT/(prefix+'predictions.npz'),**out)
    (ROOT/(prefix+'run.json')).write_text(json.dumps(dict(source=str(DATA),source_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
             src_sha256=hashlib.sha256((SRC/'src/world/transition.py').read_bytes()).hexdigest(), torch=torch.__version__,
             params=meta,seeds=list(SEEDS),steps=STEPS,actions=ACTIONS,method=list(METHODS)),indent=2))

if __name__=='__main__':
    main(within='--within' in sys.argv[1:])
