"""Matched open-loop donor/history transfer on five published RNA program ranks."""
import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def load_panel(path):
    with np.load(path, allow_pickle=False) as f:
        donors, di = np.unique(f["donor"], return_inverse=True)
        histories, hi = np.unique(f["history"], return_inverse=True)
        ids, scores, ai = f["cell"], f["score"], f["action"]
    cells = {}
    for d in range(len(donors)):
        for h in range(len(histories)):
            for a in (0, 1):
                mask = (di == d) & (hi == h) & (ai == a)
                assert np.any(mask)
                cells[d,h,a] = ids[mask], scores[mask]
    return donors, histories, cells


def cutpoints(cells, donors, complete):
    allowed = [v[1] for (d,h,a),v in cells.items() if d in donors and (a == 0 or h in complete)]
    scores = np.concatenate(allowed)
    weights = np.concatenate([np.full(len(p), 1/len(p)) for p in allowed])
    def thresholds(column):
        order = np.argsort(column, kind="stable")
        accumulated = np.cumsum(weights[order])
        return column[order[np.searchsorted(accumulated, accumulated[-1] * np.array([.25,.5,.75]))]]
    return np.stack([thresholds(col) for col in scores.T])


def cdf(scores, cuts):
    return (scores[:,:,None] <= cuts[None,:,:]).mean(0).ravel()


def profile(cells, ds, complete, cuts):
    def group(h, a):
        return np.mean([cdf(cells[d,h,a][1], cuts) for d in ds], axis=0)
    x0 = np.stack([group(h, 0) for h in range(6)])
    return x0, np.stack([group(h, 1)-x0[h] for h in complete])


def normalized(m):
    return m / max(np.trace(m), 1e-15)


def line(x, y, penalty):
    m = x.mean(0)
    centered = x-m
    gram = centered.T @ centered
    strength = max(np.trace(gram)/max(1, len(x)-1), 1e-12)
    w = np.linalg.solve(gram + np.eye(x.shape[1])*penalty*strength, centered.T @ (y-y.mean(0)))
    return y.mean(0) - m@w, w


@dataclass
class Model:
    name: str
    basis: np.ndarray
    center: np.ndarray
    ref_bias: np.ndarray
    ref_w: np.ndarray
    delta_bias: np.ndarray
    delta_w: np.ndarray
    penalty: float
    rbf_x: np.ndarray | None = None
    width: float = 1.

    def encode(self, x):
        return (x-self.center) @ self.basis

    def branch(self, x):
        z = self.encode(x)
        if self.rbf_x is not None:
            return self.delta_bias + np.exp(-((z-self.rbf_x)**2).sum(1)/(2*self.width**2))@self.delta_w
        return self.delta_bias + z@self.delta_w

    def advance(self, state, action, duration):
        # Exact integral over part of the normalized suffix interval.
        z, u, v = state
        return z, u + action*duration, v + action*duration*z

    def read(self, state):
        z, u, v = state
        return self.ref_bias + z@self.ref_w + u*self.delta_bias + v@self.delta_w


def fit_one(x, delta, full, name, penalty):
    full = np.asarray(full, dtype=int)
    center = x.mean(0)
    xc = x-center
    basis = np.eye(x.shape[1])
    if name.startswith("flow"):
        cross = (x[full]-x[full].mean(0)).T @ (delta-delta.mean(0))
        metric = normalized(xc.T@xc)
        if name in ("flow_future", "flow_future_endpoint"):
            metric = metric + normalized(cross@cross.T)
        basis = np.linalg.eigh(metric)[1][:,-2:]
    z = xc@basis
    b0, w0 = line(z, x, penalty)
    b, w = line(z[full], delta, penalty)
    m = Model(name,basis,center,b0,w0,b,w,penalty)
    if name in ("zero", "common"):
        m.delta_w[:] = 0
        m.delta_bias = delta.mean(0) if name == "common" else np.zeros_like(b)
    elif name.endswith("_endpoint"):
        b1, w1 = line(z[full], x[full]+delta, penalty)
        m.delta_bias, m.delta_w = b1-b0, w1-w0
    elif name == "direct_rbf":
        t = z[full]
        sq = ((t[:,None]-t[None,:])**2).sum(2)
        positive = sq[sq>0]
        m.width = np.sqrt(np.median(positive)) if positive.size else 1.
        kernel = np.exp(-sq/(2*m.width**2))
        # An unpenalized intercept, with an explicit sum-zero constraint on the dual weights.
        n = len(t)
        a = np.block([[kernel+penalty*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
        params = np.linalg.solve(a, np.vstack((delta,np.zeros(delta.shape[1]))))
        m.rbf_x, m.delta_w, m.delta_bias = t.copy(), params[:-1], params[-1]
    return m


NAMES = ("zero","common","direct_ridge","direct_rbf","flow_static_endpoint","flow_static",
         "flow_future_endpoint","flow_future")
PENALTIES = (.01,.1,1.,10.,100.)


def fit_methods(x, delta, complete):
    full = np.asarray(complete, dtype=int)
    methods = {}
    for name in NAMES:
        penalty = 1.
        if name not in ("zero","common"):
            def inner_loss(p):
                errors = []
                for i, h in enumerate(full):
                    keep = full != h
                    m = fit_one(x,delta[keep],full[keep],name,p)
                    errors.append(np.mean((m.branch(x[h])-delta[i])**2))
                return np.mean(errors)
            penalty = min(PENALTIES,key=inner_loss)
        methods[name] = fit_one(x,delta,full,name,penalty)
    return methods


def main(panel, out):
    donors, histories, cells = load_panel(panel)
    assert len(donors) == 3 and len(histories) == 6
    out.mkdir(parents=True, exist_ok=True)
    weights = out/"weights"
    weights.mkdir(exist_ok=True)
    records, cache = [], {}
    methods = list(NAMES)+["schedule_mean","flow_future_swap_history"]
    for d in range(3):
        train = [i for i in range(3) if i != d]
        for pair in combinations(range(6), 2):
            for phase in ("blocked","seen"):
                complete = tuple(h for h in range(6) if phase=="seen" or h not in pair)
                key = d, complete
                if key not in cache:
                    cuts = cutpoints(cells,train,complete)
                    x, delta = profile(cells,train,complete,cuts)
                    fits = fit_methods(x,delta,complete)
                    cache[key] = cuts,x,delta,fits
                    name = "_".join(map(str,complete))
                    for k,m in fits.items():
                        pars = {p:v for p,v in vars(m).items() if v is not None}
                        np.savez_compressed(weights/f"{d}_{name}_{k}.npz", **pars)
                cuts,x,delta,fits = cache[key]
                truth = np.stack([cdf(cells[d,h,1][1],cuts)-cdf(cells[d,h,0][1],cuts) for h in pair])
                preds = [np.stack([fits[k].branch(x[h]) for h in pair]) for k in NAMES]
                preds.append(np.stack([delta[complete.index(h)] if h in complete else delta.mean(0) for h in pair]))
                preds.append(preds[NAMES.index("flow_future")][::-1])
                m = fits["flow_future"]
                states = np.stack([m.encode(x[h]) for h in pair])
                for k,z in enumerate(states):
                    state = z.copy(),0.,np.zeros_like(z)
                    y0,y1 = [m.read(m.advance(state,a,1.)) for a in (0,1)]
                    y1_replay = m.read(m.advance(m.advance(state,1,.5),1,.5))
                    np.testing.assert_allclose(y1-y0,m.branch(x[pair[k]]),atol=1e-13)
                    np.testing.assert_allclose(y1_replay,y1,atol=1e-13)
                records.append((d,pair,phase,train,cuts.copy(),truth,np.stack(preds),states))
    keys = ("donor_index","pair_index","phase","train_donor","cuts","truth","pred","states")
    r = {key:np.stack(values) for key,values in zip(keys,zip(*records))}
    np.savez_compressed(out/"folds.npz", **r,method=methods,donors=donors,histories=histories)
    summary = {}
    for phase in ("blocked","seen"):
        summary[phase] = {}
        for i,name in enumerate(methods):
            group = r["phase"] == phase
            err = r["pred"][group,i]-r["truth"][group]
            d_err = err[:,0]-err[:,1]
            by_donor = {}
            for d,lbl in enumerate(donors):
                mask = r["donor_index"][group] == d
                by_donor[str(lbl)] = float(np.sqrt(np.mean(d_err[mask]**2)))
            summary[phase][name] = {"double_rmse":float(np.sqrt(np.mean(d_err**2))),
                                    "branch_rmse":float(np.sqrt(np.mean(err**2))),
                                    "donor_double_rmse":by_donor}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    main(args.panel,args.out)
