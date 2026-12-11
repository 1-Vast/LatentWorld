"""Calibrate only the additive part of each frozen pulse jump using delayed readout."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

from bridge import H, OBJECTIVES, binary, branch, factual, operator, panel, system
from transfer import match


P = np.array([2, 4, 6, 9])


def train_pairs(f):
    rows = []
    for pulse, sham, gap in match(np.flatnonzero(f.pulse), len(f.pulse)-1):
        if abs(pulse-sham) < 21:
            continue
        a, b = f.state[:, pulse-1], f.state[:, sham-1]
        y0, y1 = f.state[:, pulse-1+P, 0], f.state[:, sham-1+P, 0]
        mask = np.isfinite(np.column_stack((a,b,y0,y1))).all(axis=1)
        if mask.any():
            rows.append(np.r_[a[mask].mean(0), b[mask].mean(0), (y0[mask]-y1[mask]).mean(0)])
    out = np.asarray(rows)
    assert len(out) >= 20
    return out


def recalibrate(theta, scale, fb, days):
    g, original, gain = system(theta, fb)
    after = np.stack([expm(h*g)[0, :2] for h in P])
    due = []
    for records in days:
        active, refer = records[:,:2]/scale, records[:,2:4]/scale
        expected = ((active-refer+active@gain.T)@after.T).mean(0)
        due.append((records[:,4:]/scale[0]).mean(0)-expected)
    fit_y = np.mean(due, axis=0)
    lam = .001
    v = np.linalg.solve(after.T@after/len(P)+lam*np.eye(2), after.T@fit_y/len(P)+lam*original)
    new = theta.copy()
    new[6:8] = v
    return new, float(np.linalg.cond(after)), float(np.linalg.norm(v-original))


def models(w, scope, days):
    params, fits, shift = {}, {}, {}
    scale = w[scope+"_scale"]
    for method in OBJECTIVES:
        for fb in (False, True):
            name = method+("_feedback" if fb else "")
            new, condition, adjust = recalibrate(w[scope+"_"+name], scale, fb, days)
            params[name] = new
            fits[name] = operator(new, fb)
            shift[name] = {"condition_number": condition, "delta_l2": adjust}
    direct = {h:w[f"{scope}_direct_{h}"] for h in H}
    return scale,fits,direct,params,shift


def work(root, history, prior, out):
    out.mkdir(exist_ok=True, parents=True)
    paths = sorted((root/"irregular").glob("min*_optmean_rep?.npz"))
    fields = {p.stem: panel(p) for p in paths}
    examples = {n: train_pairs(f) for n, f in fields.items()}
    bank, saved, loo = {}, {}, {}
    result = dict(h=H, query=[4,9], training_pairs={n: len(v) for n,v in examples.items()})
    with np.load(prior/"weights.npz", allow_pickle=False) as w:
        for name, f in fields.items():
            selected = [v for n,v in examples.items() if n != name]
            scale, ops, direct, params, shift = models(w, name, selected)
            loo[name] = dict(factual=factual(f,scale,ops,direct,bank,name),
                             branch=branch(f,scale,ops,direct,bank,name), correction=shift)
            saved.update({name+"_"+m: v for m,v in params.items()})
        scale, ops, direct, params, shift = models(w,"all",list(examples.values()))
        saved.update({"all_"+m: v for m,v in params.items()})
        external = {}
        for i,p in enumerate(sorted((root/"beas").glob("20??-??-??.npz"))):
            external[p.stem] = {}
            for j,path in enumerate((p,p.parent/"rep2"/p.name)):
                key = f"beas_{i}_{j}"
                field = panel(path)
                external[p.stem][str(j+1)] = dict(factual=factual(field,scale,ops,direct,bank,key),
                                                branch=branch(field,scale,ops,direct,bank,key))
        p,q = [history/n for n in ("panel.npz","complement-panel.npz")]
        paired = {day:binary(panel(p,day+"_",onset=29),panel(q,day+"_",onset=29),
                             scale,ops,direct,bank,day) for day in ("r4","r5")}
    result.update(held_source_day=loo,external_days=external,paired_plans=paired,correction=shift)
    np.savez_compressed(out/"weights.npz", **saved)
    np.savez_compressed(out/"predictions.npz", **bank)
    (out/"calibrated_scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    work(*(Path(v) for v in sys.argv[1:]))
