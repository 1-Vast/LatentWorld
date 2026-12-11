"""Fit two stage-conditioned time maps from measured population histories."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Settings:
    refit: bool = False
    future: float = 0.0
    agreement: float = 0.0
    shared: float = 0.0
    penalty: float = 0.35
    balance: float = 0.0
    nonlinear: bool = False
    deployment: float = 0.0


ROUNDS = (("refit", True), ("future", 0.6), ("agreement", 0.45),
          ("shared", 0.7), ("penalty", 1.8), ("balance", 0.5),
          ("nonlinear", True), ("future", 2.4), ("agreement", 2.0),
          ("deployment", 0.6))
STEPS = 48


class TimeMaps:
    def __init__(self, base, maps, bend, scale):
        self.base = base
        self.maps = maps
        self.bend = bend
        self.scale = scale

    def step(self, state, h):
        z, tail, s = state
        nonlinear = self.scale * np.tanh(z / self.scale) - z
        next_z = z @ self.maps[h][s] + nonlinear * self.bend[h][s]
        return next_z, tail * self.base.c.tail ** h, s + h

    def forecast(self, x, route, actual=None, middle=None):
        b = self.base
        prob, states = b.initial_state(x, b.a["genes"])
        if route == "oracle":
            prob = np.eye(len(states))[actual]
        elif route == "uniform":
            prob[:] = 1 / len(states)
        paths = []
        for state in states:
            if route == "direct":
                final = self.step(state, 2)
            else:
                first = self.step(state, 1)
                if route == "restart":
                    first = b.encode(middle, first[2])
                elif route == "sham":
                    first = (state[0], state[1], first[2])
                elif route == "no_bias":
                    first = (np.zeros_like(first[0]), np.zeros_like(first[1]), first[2])
                final = self.step(first, 1)
            paths.append(final)
        return b.readout(paths, prob)


def learn(base, x, groups, cfg, *, force=False):
    """Both heads see all dated examples; no held-out group enters this function."""
    import torch

    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)
    z = np.stack([base.encode(x[:, s], s)[0] for s in range(x.shape[1])], axis=1)
    counts = {g: np.sum(groups == g) for g in set(groups)}
    weight = np.array([1. / counts[g] for g in groups])
    weight /= weight.sum()
    local_scale = np.sqrt(np.einsum("n,nsr->r", weight, z * z) / z.shape[1]).clip(1e-5)
    rank = z.shape[-1]
    initial = {h:base.a["map"+str(h)] for h in (1,2)}
    if cfg == Settings() and not force:
        return TimeMaps(base, initial, {h:np.zeros(a.shape[:2]) for h,a in initial.items()}, local_scale)

    Z, W = t(z), t(weight)
    std = t(local_scale)
    scale = std ** cfg.balance * std.square().mean().sqrt() ** (1-cfg.balance)
    original = {h:t(a) for h,a in initial.items()}
    local = {h:torch.nn.Parameter(torch.zeros_like(a)) for h,a in original.items()}
    common = {h:torch.nn.Parameter(torch.zeros_like(a[0])) for h,a in original.items()}
    curve = {h:torch.nn.Parameter(torch.zeros_like(a[:,:,0])) for h,a in original.items()}
    params = list(local.values())
    if cfg.shared: params.extend(common.values())
    if cfg.nonlinear: params.extend(curve.values())
    optimizer = torch.optim.Adam(params, lr=0.012)

    def matrices(h):
        return original[h] + (1-cfg.shared)*local[h] + cfg.shared*common[h]

    def move(v, h, offset=0):
        m = matrices(h)[offset:offset+v.shape[1]]
        out = torch.einsum("nsr,srv->nsv",v,m)
        if cfg.nonlinear:
            out = out + (std*torch.tanh(v/std)-v)*curve[h][offset:offset+v.shape[1]]
        return out

    def distance(pred, target):
        return torch.sum(W * ((pred-target)/scale).square().mean(dim=(1,2)))

    if cfg.deployment:
        # For every measured training origin, consider ALL feasible starting days, as at deployment.
        n, stages, g = x.shape
        src = x[:,:-2].reshape(-1,g)
        prob, possible = base.initial_state(src,base.a["genes"])
        Q = t(prob)
        start = t(np.stack([state[0] for state in possible],axis=1))
        tail = t(np.stack([state[1] for state in possible],axis=1)) * base.c.tail**2
        ref = t(base.a["reference"][2:])
        basis = t(base.a["basis"])
        target = t(x[:,2:].reshape(-1,g))
        weights = t(np.repeat(weight,stages-2)/(stages-2))
        def rna_loss(v):
            pred = ref + v@basis.T + tail
            norm = pred-pred.mean(-1,keepdim=True)
            pred = (1-base.c.radius)*pred + base.c.radius*norm/norm.std(-1,unbiased=False,keepdim=True).clamp(min=1e-8)
            error = ((Q.unsqueeze(-1)*pred).sum(1)-target).square().mean(-1)
            return (weights*error).sum() * (g/rank) / (std.square().mean())

    for _ in range(STEPS):
        optimizer.zero_grad()
        one = move(Z[:,:-1],1)
        direct = move(Z[:,:-2],2)
        two = move(one[:,:-1],1,1)
        loss = distance(one,Z[:,1:]) + distance(direct,Z[:,2:])
        loss = loss + cfg.future*distance(two,Z[:,2:]) + cfg.agreement*distance(two,direct)
        # One regularization scale for the two heads, even when there are fewer 48 h edges.
        penalty = sum((local[h].square().mean()+cfg.shared*common[h].square().mean()) * rank
                      + float(cfg.nonlinear)*curve[h].square().mean() for h in (1,2))
        loss = loss + cfg.penalty*penalty
        if cfg.deployment:
            loss = loss + cfg.deployment*(rna_loss(move(move(start,1),1,1)) + rna_loss(move(start,2)))
        loss.backward()
        optimizer.step()

    return TimeMaps(base,{h:matrices(h).detach().numpy() for h in (1,2)},
                    {h:curve[h].detach().numpy() for h in (1,2)},local_scale)
