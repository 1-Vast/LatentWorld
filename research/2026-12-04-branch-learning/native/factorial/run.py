"""Factorial comparison on the native LatentWorld two-step interface."""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from experiment import CONFIG, LatentWorld, advance, evaluate, prep, square_components, tens
from src.world.transition import ProgramAnchoredTransition

KINDS = ('rank3', 'mlp4')
LOSSES = ('state', 'both')


class ActionResidual(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.context = nn.Linear(34, 16, bias=False)
        if kind == 'rank3':
            self.state = nn.Linear(16, 3, bias=False)
            self.state_gate = nn.Linear(16, 3, bias=False)
            self.action_gate = nn.Linear(16, 3, bias=False)
            self.output = nn.Linear(3, 16, bias=False)
        else:
            self.joint = nn.Linear(32, 4, bias=False)
            self.output = nn.Linear(4, 16, bias=False)
        nn.init.zeros_(self.output.weight)
        self.enabled = True

    def forward(self, m, c):
        k = self.context(c)[:, None]
        if self.kind == 'rank3':
            h = self.state(m) * torch.tanh(self.state_gate(m) + self.action_gate(k))
        else:
            h = torch.tanh(self.joint(torch.cat([m, k.expand_as(m)], dim=-1)))
        return self.output(h)


class CandidateTransition(ProgramAnchoredTransition):
    def __init__(self, c, kind):
        super().__init__(c)
        self.extra = ActionResidual(kind)

    def _program_contrast(self, module, m, ac, reference_ac):
        base = super()._program_contrast(module, m, ac, reference_ac)
        if module is self.self_action and self.extra.enabled:
            base = base + (self.extra(m, ac) - self.extra(m, reference_ac))
        return base


def model(seed, fold, kind, device='cuda'):
    torch.manual_seed(seed + 20261204)
    w = LatentWorld(CONFIG).to(device)
    weights = torch.load(ROOT / 'artifacts' / f'init-{fold}-{seed}.pt', weights_only=True)
    w.load_state_dict(weights['weights'])
    tr = CandidateTransition(CONFIG, kind).to(device)
    missing, extra = tr.load_state_dict(w.transition.state_dict(), strict=False)
    assert all(n.startswith('extra.') for n in missing) and not extra
    assert sum(p.numel() for p in tr.extra.parameters()) == 736
    w.transition = tr
    return w


def run(args):
    os.chdir(ROOT / 'poison' if args.poison else ROOT)
    path = HERE / ('poison-checkpoints' if args.poison else 'artifacts')
    path.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for f in args.folds:
        d, xs, mean, scale = prep(f)
        idx = np.flatnonzero(d['fold'] != f)
        te = np.flatnonzero(d['fold'] == f)
        count = d['count'][idx]
        masks = [tens((count[:,j:j+2] > 0).all(1)) for j in (1,3)]
        yt = tens(d['target'][idx].astype(np.float32))
        for seed, kind, objective in itertools.product(args.seeds, KINDS, LOSSES):
            w = model(seed, f, kind)
            with torch.no_grad():
                pred = advance(w, xs[0], idx[:2], mean, scale, False)[-1]
                w.transition.extra.enabled = False
                bare = advance(w, xs[0], idx[:2], mean, scale, False)[-1]
                w.transition.extra.enabled = True
                assert torch.equal(pred,bare)
            opt = torch.optim.AdamW(itertools.chain(w.encoder.parameters(), w.decoder.parameters(),
                                                    w.transition.parameters()), lr=.001)
            weight = .5 if objective == 'both' else 0.
            trace = []
            for it in range(100):
                opt.zero_grad(set_to_none=True)
                _, middle, _, mid, end = advance(w, xs[0], idx, mean, scale, False)
                loss = []
                for y, mask, start in zip((mid, end), masks, (1,3)):
                    state, branch, interaction = square_components(y[mask], yt[mask,start:start+2])
                    loss.append(state + weight*branch + weight*interaction)
                if it == 0:
                    g = torch.autograd.grad(loss[1], middle['z'], retain_graph=True)[0]
                    grad = float(g.norm())
                    assert grad > 0.
                total = sum(loss)/2
                total.backward()
                torch.nn.utils.clip_grad_norm_(w.parameters(), 2.)
                opt.step()
                if it in (0,49,99):
                    trace.append(float(total.detach()))
            tag=f'{f}-{seed}-{kind}-{objective}'
            w.eval()
            torch.save(w.state_dict(),path/(tag+'.pt'))
            evaluate(w,d,xs,f,mean,scale,False,path/(tag+'.npz'))
            with torch.no_grad():
                w.transition.extra.enabled = False
                _, _, _, mid, end = advance(w,xs[0],te,mean,scale,False)
                np.savez_compressed(path/(tag+'-disabled.npz'),mid=mid.cpu().numpy(),end=end.cpu().numpy())
            print(json.dumps(dict(tag=tag, parameters=sum(p.numel() for p in w.parameters()),
                                  extra=736, gradient=grad, training_loss=trace)), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--poison', action='store_true')
    parser.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[71,103])
    run(parser.parse_args())
