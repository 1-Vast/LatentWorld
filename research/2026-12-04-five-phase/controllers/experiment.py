"""Two equal-parameter controllers in the same native population world."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from branch_world import build_world
from train_panel import Panel, forward_panel
from src.world.config import WorldConfig


METHOD = Path(os.environ["PANEL_METHOD"])
OUT = Path("artifacts")
KINDS = ("mlp", "attention")
SEEDS = (71, 103)
MILESTONES = (24, 100)


class TwoTokenOperator(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        g, rank, d = cfg.groups, 3, 4
        self.context = nn.Linear(cfg.action_dim + cfg.width, g, bias=False)
        self.state_basis = nn.Linear(g, rank, bias=False)
        self.state_token = nn.Linear(g, d, bias=False)
        self.context_token = nn.Linear(g, d, bias=False)
        self.gate = nn.Linear(d, rank, bias=False)
        self.output = nn.Linear(rank, g, bias=False)
        nn.init.zeros_(self.output.weight)
        self.kind = kind
        if kind == "attention":
            self.controller = nn.TransformerEncoderLayer(d, 1, dim_feedforward=6, dropout=0.,
                activation="gelu", bias=False, batch_first=True)
        elif kind == "mlp":
            self.controller = nn.Sequential(nn.Linear(2*d,10,bias=False), nn.GELU(), nn.Linear(10,d,bias=False))
        else:
            raise ValueError(kind)
        assert sum(p.numel() for p in self.controller.parameters()) == 120

    def forward(self, m, ac):
        s = self.state_token(m)
        c = self.context_token(self.context(ac))[:,None].expand_as(s)
        if self.kind == "attention":
            tokens = torch.stack((s,c),dim=-2).flatten(0,1)
            control = self.controller(tokens)[:,0].reshape_as(s)
        else:
            control = s + self.controller(torch.cat((s,c),dim=-1))
        return self.output(self.state_basis(m) * self.gate(control).tanh())


def initialize(kind, seed):
    torch.manual_seed(seed)
    cfg = WorldConfig(**json.loads((METHOD / "config.json").read_text()))
    world = build_world(cfg,"lowrank",3)
    world.transition.extra = TwoTokenOperator(cfg,kind)
    return world.cuda()


def panels(fold):
    f = METHOD / "artifacts" / f"fold{fold}.npz"
    return Panel(f,"train","cuda",labels=True), Panel(f,"test","cuda",labels=False)


def fit(fold, seed, kind):
    train, test = panels(fold)
    mean, scale = train.source_scale()
    world = initialize(kind,seed)
    opt = torch.optim.AdamW(world.parameters(),lr=0.001)
    for step in range(1,101):
        world.train()
        opt.zero_grad(set_to_none=True)
        _, l, _ = forward_panel(world,train,mean,scale,"paths")
        (l["state"]+.5*(l["branch"]+l["interaction"])).backward()
        torch.nn.utils.clip_grad_norm_(world.parameters(),2.)
        opt.step()
        if step in MILESTONES:
            world.eval()
            with torch.no_grad():
                pred,_,_ = forward_panel(world,test,mean,scale,"paths")
            tag = OUT / f"{fold}-{seed}-{kind}-{step}"
            np.savez_compressed(tag.with_suffix(".npz"), prediction=pred.cpu().numpy(),ids=test.ids)
            torch.save(dict(weights=world.state_dict(),mean=mean,scale=scale),tag.with_suffix(".pt"))
            print(tag,flush=True)


def configure():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold",type=int,choices=range(5))
    args = p.parse_args()
    configure()
    OUT.mkdir(exist_ok=True)
    folds = range(5) if args.fold is None else [args.fold]
    for f in folds:
        for s in SEEDS:
            for k in KINDS:
                fit(f,s,k)
