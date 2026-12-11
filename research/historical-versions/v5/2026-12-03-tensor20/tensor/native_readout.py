"""Matched native transition and CP readouts on the frozen IRIS nested design."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from study import Fold, read, write


SEEDS = (17,29,41,53,67)
ROUTES = ("open","measured")
MODELS = ("native","cp9")
STEPS = 15


class Native(nn.Module):
    def __init__(self):
        super().__init__()
        from src.world.config import WorldConfig
        from src.world.transition import ProgramAnchoredTransition
        cfg = WorldConfig.small(64, groups=2,latent=4,width=8,heads=2,action_dim=6)
        self.operator = ProgramAnchoredTransition(cfg)
        self.readout = nn.Linear(4,64,bias=False)

    def forward(self,z,a):
        field = self.operator(z[:,None],torch.ones((len(z),1),dtype=torch.bool),
                              a[:,None],torch.zeros_like(a[:,None]),
                              source_kind="pretreatment",spatial_mode="off")
        return self.readout(field["delta_self"][:,0])


class CP(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Linear(4,9)
        self.action = nn.Linear(6,9,bias=False)
        self.output = nn.Linear(9,64,bias=False)

    def forward(self,z,a):
        return self.output(self.state(z)*self.action(a))


def fit(f,route,model,seed,query):
    torch.manual_seed(seed)
    m = Native() if model=="native" else CP()
    opt = torch.optim.Adam(m.parameters(),lr=.004)
    # Exclude the terminal outcomes of the held prefixes from fit; all predictions
    # are evaluated on prespecified design rows, whose actions are known.
    idx = np.unique(np.r_[f.i,f.j,np.concatenate([f.d["ends"][g] for g in query])])
    lookup = {g:i for i,g in enumerate(idx)}
    i = [lookup[g] for g in f.i]
    j = [lookup[g] for g in f.j]
    z = torch.tensor(f.z[route][f.d["g"][idx]],dtype=torch.float32)
    a = torch.tensor(f.action[idx],dtype=torch.float32)
    y = torch.tensor(f.dy-f.base[f.i]+f.base[f.j],dtype=torch.float32)
    w = torch.tensor(f.pw/f.pw.sum(),dtype=torch.float32)
    with torch.no_grad():
        initial = m(z,a)
    preds = []
    size = {}
    for step in range(STEPS):
        p = m(z,a)-initial
        preds.append(p.detach().numpy().astype(float)+f.base[idx])
        if step==STEPS-1:
            break
        opt.zero_grad()
        loss = ((p[i]-p[j]-y).square().mean(1)*w).sum()
        loss.backward()
        if not size:
            size = dict(total=sum(p.numel() for p in m.parameters()),
                        in_backward=sum(p.numel() for p in m.parameters() if p.grad is not None),
                        initially_nonzero_gradient=int(sum((p.grad!=0).sum().item() for p in m.parameters() if p.grad is not None)))
        opt.step()
    all_p = np.array(preds)
    return {g:all_p[:,[lookup[i] for i in f.ij[g][:,0]]]-all_p[:,[lookup[i] for i in f.ij[g][:,1]]]
            for g in query},size


def normalized_sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def main(args):
    sys.path.insert(0,str(args.core.resolve()))
    torch.set_num_threads(1)
    d = read(args)
    branches = d["branches"]
    args.out.mkdir(exist_ok=True,parents=True)
    cache = {}
    sizes = {}
    def train(held):
        held = tuple(sorted(held))
        if held not in cache:
            f = Fold(d,[k for k in d["linked"] if k not in held])
            runs = {}
            for route,model in itertools.product(ROUTES,MODELS):
                seeds = []
                for seed in SEEDS:
                    pred,size = fit(f,route,model,seed,held)
                    seeds.append(pred)
                    sizes.setdefault(model,size)
                runs[route,model] = {h:np.stack([p[h] for p in seeds]) for h in held}
            cache[held] = f,runs
        return cache[held]
    all_selection = {}
    for held in itertools.combinations(branches,2):
        dev = [k for k in branches if k not in held]
        scores = {(r,m):[] for r,m in itertools.product(ROUTES,MODELS)}
        for h in dev:
            f,runs = train((*held,h))
            i,j = f.ij[h].T
            truth = f.y[i]-f.y[j]
            for key in scores:
                # seeds x steps x contrasts x genes; average seed and contrast RMSE.
                errors = np.sqrt(np.mean((runs[key][h]-truth)**2,axis=-1))
                scores[key].append(errors.mean(axis=(0,2)))
        all_selection["_".join(map(str,held))] = {
            r+"_"+m:dict(step=int(np.argmin(np.mean(scores[r,m],axis=0))),
                         inner=np.array(scores[r,m]).tolist()) for r,m in scores}
    corefile = args.core/"src"/"world"/"transition.py"
    lock = dict(splits=all_selection,seeds=SEEDS,normalized_core_sha256=normalized_sha(corefile),
                normalized_script_sha256=normalized_sha(Path(__file__)),
                normalized_protocol_sha256=normalized_sha(Path(__file__).with_name("NATIVE-PROTOCOL.md")),
                torch=torch.__version__,size=sizes)
    write(args.out/"native_development.json",lock)
    del cache
    cache = {}
    arrays = {}
    rows = []
    for held in itertools.combinations(branches,2):
        f,runs = train(held)
        name = "_".join(map(str,held))
        for h in held:
            i,j = f.ij[h].T
            tag = f"f{name}_g{h}"
            truth = f.y[i]-f.y[j]
            arrays[tag+"_truth"] = truth
            row = dict(key=tag,prefix=int(h),scores={})
            for (r,m),p in runs.items():
                key = r+"_"+m
                step = all_selection[name][key]["step"]
                pred = p[h][:,step]
                arrays[tag+"_"+key] = pred
                err = np.sqrt(np.mean((pred-truth)**2,axis=-1)).mean(axis=1)
                row["scores"][key] = err.tolist()
            rows.append(row)
    means = {}
    per = {}
    for key in rows[0]["scores"]:
        per[key] = {str(h):float(np.mean([r["scores"][key] for r in rows if r["prefix"]==h])) for h in branches}
        means[key] = float(np.mean(list(per[key].values())))
    np.savez_compressed(args.out/"native_predictions.npz",**arrays)
    write(args.out/"native_scores.json",dict(rows=rows,prefix=per,mean=means,
            development_sha256=hashlib.sha256((args.out/"native_development.json").read_bytes()).hexdigest()))
    print(json.dumps(means),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","counts","annotation","core"):
        p.add_argument("--"+name,required=True,type=Path)
    main(p.parse_args())
