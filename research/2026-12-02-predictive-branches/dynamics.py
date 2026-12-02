"""A shared, context-conditioned low-rank transition fitted to sparse real clone histories."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT = dict(rank=12, terminal=0., contrast=0., centered=0., paired_reference=False,
               source_directions=0., phase_slope=False, arm_rank=0, mid_contrast=0.,
               memory=0, nonlinear=False, counts=False, tail_directions=0., robust=False,
               consistency=0., geometry=0., penalty=.0005, equal_stages=False, interaction=True)

PROPOSALS = [
    ("open_endpoints", {"terminal": 1.}),
    ("paired_response", {"contrast": 1.}),
    ("centered_response", {"centered": 1.}),
    ("paired_reference", {"paired_reference": True}),
    ("predictive_source_basis", {"source_directions": .35}),
    ("smaller_state", {"rank": 6}),
    ("wider_state", {"rank": 20}),
    ("phase_slope", {"phase_slope": True}),
    ("rank_two_context", {"arm_rank": 2}),
    ("paired_intermediate", {"mid_contrast": 1.}),
    ("four_memory_coordinates", {"memory": 4}),
    ("smooth_transition", {"nonlinear": True}),
    ("cell_count_weight", {"counts": True}),
    ("predictive_tail_basis", {"tail_directions": .35}),
    ("robust_edge_loss", {"robust": True}),
    ("restart_consistency", {"consistency": 1.}),
    ("clone_geometry", {"geometry": .25}),
    ("stronger_regularization", {"penalty": .01}),
    ("stage_balanced_basis", {"equal_stages": True}),
    ("remove_context_slope", {"interaction": False}),
]


def unit_trace(mat):
    return mat / max(np.trace(mat), 1e-12)


def predictive_axes(x, y):
    cross = (x-x.mean(0)).T @ (y-y.mean(0)) / len(x)
    return unit_trace(cross @ cross.T)


def initialize(x, n, cfg):
    available = [x[n[:,s]>0,s] for s in range(5)]
    center = np.stack([a.mean(0) for a in available])
    paired = (n[:,[0,3,4]]>0).all(1)
    if cfg["paired_reference"]:
        center[3:5] = x[paired,3:5].mean(0)
    deviations = [a-a.mean(0) for a in available]
    if cfg["equal_stages"]:
        cov = sum(unit_trace(a.T @ a) for a in deviations)/5
    else:
        cov = unit_trace(sum(a.T @ a for a in deviations))
    if cfg["source_directions"]:
        cov += cfg["source_directions"] * predictive_axes(x[paired,0],x[paired,3]-x[paired,4])
    if cfg["tail_directions"]:
        for s in (1,2):
            ok = (n[:,s]>0) & (n[:,s+2]>0)
            cov += .5 * cfg["tail_directions"] * predictive_axes(x[ok,s],x[ok,s+2])
    width = cfg["rank"] + cfg["memory"]
    axes = np.linalg.eigh(cov)[1][:,-width:][:,::-1].copy()
    # Reproducible sign convention also fixes the orientation of nonlinear coordinates.
    axes *= np.sign(axes[np.abs(axes).argmax(0),np.arange(width)])
    return center, axes


class SharedTransition(nn.Module):
    def __init__(self, cfg, center, axes):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("axes", torch.as_tensor(axes, dtype=torch.float32))
        width = axes.shape[1]
        self.main = nn.Parameter(torch.eye(width)*.4)
        self.intercept = nn.Parameter(torch.zeros(2,2,width))
        if cfg["interaction"]:
            if cfg["arm_rank"]:
                self.left = nn.Parameter(torch.randn(width,cfg["arm_rank"])*.1)
                self.right = nn.Parameter(torch.zeros(cfg["arm_rank"],width))
            else:
                self.context = nn.Parameter(torch.zeros(width,width))
        if cfg["phase_slope"]:
            self.phase = nn.Parameter(torch.zeros(width,width))
        if cfg["nonlinear"]:
            self.hidden = nn.Linear(width,width)
            self.output = nn.Linear(width,width,bias=False)
            nn.init.zeros_(self.output.weight)

    def encode(self, observed, stage):
        return (observed-self.center[stage]) @ self.axes

    def decode(self, state, stage):
        r = self.cfg["rank"]
        return state[..., :r] @ self.axes[:, :r].T + self.center[stage]

    def step(self, state, arm, phase):
        matrix = self.main
        if self.cfg["interaction"]:
            adjustment = self.left @ self.right if self.cfg["arm_rank"] else self.context
            matrix = matrix + (1 if arm == 0 else -1)*adjustment
        if self.cfg["phase_slope"]:
            matrix = matrix + phase*self.phase
        next_state = state @ matrix + self.intercept[phase,arm]
        if self.cfg["nonlinear"]:
            next_state = next_state + self.output(torch.tanh(self.hidden(state)))
        return next_state


def fit_model(xtrain, ntrain, config, seed=1729, direct=False):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x = np.asarray(xtrain, dtype=np.float64)
    n = np.asarray(ntrain)
    model = SharedTransition(config, *initialize(x,n,config))
    data = torch.tensor(x, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=.012)

    def observations(stages):
        idx = np.flatnonzero((n[:,stages]>0).all(1))
        min_count = n[idx][:,stages].min(1)
        weight = np.minimum(np.sqrt(min_count),3.) if config["counts"] else np.ones(len(idx))
        return idx, torch.tensor(weight/weight.mean(),dtype=torch.float32)

    def loss(error, weight, robust=False):
        values = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none",beta=.4) if robust else error.square()
        return (values.mean(-1)*weight).mean()

    adjacent = []
    endpoints = []
    complete_paths = []
    for arm in (0,1):
        for phase, (source,target) in enumerate(((0,1+arm),(1+arm,3+arm))):
            idx, w = observations([source,target])
            adjacent.append((model.encode(data[idx,source],source),data[idx,target],w,arm,phase,target))
        idx,w = observations([0,3+arm])
        endpoints.append((model.encode(data[idx,0],0),data[idx,3+arm],w,arm))
        idx,w = observations([0,1+arm,3+arm])
        complete_paths.append((model.encode(data[idx,0],0),model.encode(data[idx,1+arm],1+arm),w,arm))
    idx,w_pair = observations([0,3,4])
    z_pair = model.encode(data[idx,0],0)
    delta = data[idx,3] - data[idx,4]
    mid_idx,w_mid = observations([0,1,2])
    z_mid = model.encode(data[mid_idx,0],0)
    mid_delta = data[mid_idx,1]-data[mid_idx,2]

    def rolled(z, arm):
        m = z if direct else model.step(z,arm,0)
        return model.decode(model.step(m,arm,1),3+arm)

    for _ in range(90):
        optimizer.zero_grad()
        obj = sum(loss(model.decode(model.step(z,a,p),t)-y,w,config["robust"])
                  for z,y,w,a,p,t in adjacent)/len(adjacent)
        if config["terminal"]:
            obj = obj + config["terminal"]*sum(loss(rolled(z,a)-y,w) for z,y,w,a in endpoints)/2
        if config["contrast"] or config["centered"] or config["geometry"]:
            pred = rolled(z_pair,0)-rolled(z_pair,1)
            err = pred-delta
            obj = obj + config["contrast"]*loss(err,w_pair)
            obj = obj + config["centered"]*loss(err-err.mean(0),w_pair)
            if config["geometry"]:
                cp,cy = pred-pred.mean(0),delta-delta.mean(0)
                obj = obj + config["geometry"]*((cp@cp.T-cy@cy.T)/pred.shape[1]).square().mean()
        if config["mid_contrast"]:
            pm = model.decode(model.step(z_mid,0,0),1)-model.decode(model.step(z_mid,1,0),2)
            obj = obj + config["mid_contrast"]*loss(pm-mid_delta,w_mid)
        if config["consistency"]:
            for z,mid,w,a in complete_paths:
                teacher = model.decode(model.step(mid,a,1),3+a).detach()
                obj = obj + config["consistency"]*.5*loss(rolled(z,a)-teacher,w)
        obj = obj + config["penalty"]*sum(p.square().mean() for p in model.parameters())
        obj.backward()
        optimizer.step()
    return model.eval()
