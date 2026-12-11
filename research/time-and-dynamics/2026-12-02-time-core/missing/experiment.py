"""Fit on declared training dates and groups; freeze development before reading test outcomes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parents[2]
PREV = RESEARCH / "time-and-duration/2026-12-02-time-model"
sys.path.insert(0, str(PREV))
from model import Model

FILES = {"cuomo": RESEARCH / "2026-12-01-server-rollout/inputs/cuomo.npz",
         "jerber": RESEARCH / "2026-12-01-partial-observation/intervals/jerber_means.npz",
         "wot": PREV / "wot.npz"}
CONDITIONS = ("Dox", "2i", "serum")
MEMORY = json.loads((PREV / "development.json").read_bytes())["incumbent"]
BASE = dict(method="midpoint", scale=False, precision=False, local=False, temperature=1., beta=0., snap=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def human_split(name, phase):
    with np.load(FILES[name]) as d:
        x = d["mean"]
        ok = np.isfinite(x).all((1, 2)) & (d["cells" if name == "cuomo" else "counts"].min(1) >= 10)
        if name == "cuomo":
            group = d["experiment"]
            eligible, held = ok & (d["split"] == "train"), ok & (d["split"] == "test")
            keys = sorted(set(group[eligible]), key=lambda s: hashlib.sha256(s.encode()).digest())
            dev = eligible & np.isin(group, keys[:3])
            hours = np.arange(4.) * 24
        else:
            group = d["donor"]
            held = ok & (d["unit"] == "pool1")
            eligible = ok & (d["unit"] == "pool10") & ~np.isin(group, group[held])
            dev = eligible & np.array([hashlib.sha256(s.encode()).digest()[0] < 52 for s in group])
            hours = d["days"].astype(float) * 24
        which = dev if phase == "dev" else held
        return Panel(x[eligible & ~dev], hours, d["gene"], x[which], hours, group[which])


def wot_split(condition, phase, sparse):
    with np.load(FILES["wot"]) as d:
        def indices(batch):
            ix = np.flatnonzero((d["condition"] == condition) & (d["batch"] == batch))
            return ix[np.argsort(d["days"][ix])]
        tr = indices("C1")
        query = tr if phase == "dev" else indices("C2")
        hours = 24 * d["days"][query]
        assert np.array_equal(hours, 24 * d["days"][tr])
        n = len(hours)
        stride = 3 if phase == "dev" else (2 if sparse else 1)
        fit = np.unique(np.r_[np.arange(0, n, stride), n-1])
        missing = set(range(n)) - set(fit.tolist())
        return Panel(d["x"][None, tr[fit]], hours[fit], d["gene"], d["x"][None, query], hours,
                     np.array(["C1" if phase == "dev" else "C2"]),
                     starts=missing if phase == "dev" or sparse else None,
                     ends=missing if phase == "dev" else None)


class Panel:
    def __init__(self, train, dates, genes, x, hours, groups, starts=None, ends=None):
        self.model = Model(train, dates, genes)
        self.x, self.hours, self.groups = x, hours, groups
        self.pairs = np.array([(i,j) for i in range(len(hours)-1) for j in range(i+1,min(i+5,len(hours)))
                               if (starts is None or i in starts) and (ends is None or j in ends)])

    def locate(self, cfg, x):
        m = self.model
        t = m.times
        shape = (len(x),1)
        def point(v):
            return v.reshape(shape), np.ones(shape)
        if cfg["method"] == "midpoint":
            return point(np.full(len(x), (t[0]+t[-1])/2))
        if cfg["method"] == "beta" or cfg["beta"]:
            b = m.phase(x, None, {"phase":"rna","integrate":False}, unknown="rna").ravel().clip(t[0],t[-1])
            if cfg["method"] == "beta":
                return point(b)
        axis = np.ones(x.shape[-1])
        if cfg["scale"]:
            axis /= np.maximum(.05, m.x.reshape(-1,x.shape[-1]).std(0))
        if cfg["precision"] and len(m.x)>1:
            noise = ((m.x-m.mean)**2).mean(axis=(0,1))
            axis /= np.sqrt(1+noise/max(.0025,np.median(noise)))
        centers = m.mean * axis
        q = x * axis
        if cfg["method"] == "nearest":
            nearest = np.mean((q[:,None]-centers[None])**2,axis=-1).argmin(1)
            return point(t[nearest])
        direction = np.diff(centers,axis=0)
        rel = q[:,None]-centers[None,:-1]
        fraction = ((rel*direction).sum(2)/np.maximum(1e-12,(direction**2).sum(1))).clip(0,1)
        d2 = np.mean((rel-fraction[...,None]*direction)**2,axis=2)
        if cfg["snap"]:
            fraction = np.where(fraction<.1,0,np.where(fraction>.9,1,fraction))
        positions = t[:-1] + fraction*np.diff(t)
        if cfg["method"] == "geometry":
            idx = np.arange(len(x)),d2.argmin(1)
            pos, weights = point(positions[idx])
        elif cfg["method"] == "distribution":
            # One closest point per reference segment. The prior accounts for segment length.
            temp = max(1e-8,np.median((direction**2).mean(1))*.25*cfg["temperature"])
            logmass = np.log(np.diff(t))[None] - d2/temp
            if cfg["local"] and logmass.shape[1]>2:
                ix = np.argsort(d2,axis=1)[:,2:]
                np.put_along_axis(logmass,ix,-np.inf,axis=1)
            pos, weights = positions, softmax(logmass,axis=1)
        else:
            raise ValueError(cfg["method"])
        if cfg["beta"]:
            pos = np.column_stack([pos,b])
            weights = np.column_stack([weights*(1-cfg["beta"]),np.full(len(q),cfg["beta"])])
        return pos, weights

    def reference(self, positions, weights):
        m = self.model
        clipped = positions.clip(m.times[0],m.times[-1])
        ix = (np.searchsorted(m.times,clipped,side="right")-1).clip(0,len(m.times)-2)
        f = (clipped-m.times[ix])/(m.times[ix+1]-m.times[ix])
        return np.sum(weights[...,None]*((1-f[...,None])*m.mean[ix]+f[...,None]*m.mean[ix+1]), axis=1)

    def forecast(self, x, positions, weights, durations):
        state = x
        forecasts = [state]
        for dt in durations:
            start = self.reference(positions, weights)
            positions = positions + dt
            end = self.reference(positions, weights)
            state = end + self.model.memory(state-start, dt, MEMORY)
            forecasts.append(state)
        return forecasts

    def predict(self, cfg, mask="all", duration="actual", baseline=None):
        pairs, x, t = self.pairs, self.x, self.hours
        forecasts, unknown_origin = {}, {}
        estimate = np.full(x.shape[:2], np.nan)
        for i in sorted(set(pairs[:,0])):
            pos, weights = self.locate(cfg,x[:,i])
            if mask == "all":
                missing = np.ones(len(x),bool)
            elif mask == "late":
                missing = np.full(len(x), t[i] >= (t[0]+t[-1])/2)
            elif mask == "half":
                missing = np.array([hashlib.sha256(f"{g}/{t[i]}".encode()).digest()[0] < 128 for g in self.groups])
            else:
                missing = np.zeros(len(x),bool)
            pos = np.where(missing[:,None],pos,t[i])
            estimate[:,i] = (pos*weights).sum(1)
            jmax = max(pairs[pairs[:,0]==i,1])
            dt = np.diff(t[i:jmax+1])
            if duration == "uniform":
                dt = np.full(len(dt), self.model.h)
            if duration == "double":
                dt = 2*dt
            forecasts[i] = self.forecast(x[:,i],pos,weights,dt)
            unknown_origin[i] = missing
        pred = np.stack([forecasts[i][j-i] for i,j in pairs],axis=1)
        if baseline == "persist":
            pred = x[:,pairs[:,0]].copy()
        if baseline == "reference":
            pred = np.stack([np.broadcast_to(self.reference(np.array([[t[j]]]),np.ones((1,1))),
                                               x[:,i].shape) for i,j in pairs],axis=1)
        return pred, estimate, np.stack([unknown_origin[i] for i in sorted(unknown_origin)],axis=1)


def metrics(panel, forecast, estimate, mask):
    pairs = panel.pairs
    target = panel.x[:,pairs[:,1]]
    rmse = np.sqrt(np.mean((forecast-target)**2,axis=-1))
    starts = np.unique(pairs[:,0])
    error = abs(estimate[:,starts]-panel.hours[starts])/24
    hops = np.diff(pairs,axis=1).ravel()
    bygroup, time, unavailable = {}, {}, []
    for group in sorted(set(panel.groups)):
        select = panel.groups == group
        bygroup[str(group)] = {str(h):float(rmse[select][:,hops==h].mean()) for h in np.unique(hops)}
        time[str(group)] = float(error[select].mean())
        if mask[select].any():
            unavailable.append(error[select][mask[select]].mean())
    horizon = {h:float(np.mean([row[h] for row in bygroup.values()])) for h in next(iter(bygroup.values()))}
    return dict(rmse=float(np.mean(list(horizon.values()))), horizon=horizon,
                time_mae_days=float(np.mean(list(time.values()))), missing_mae_days=float(np.mean(unavailable)) if unavailable else None,
                missing_fraction=float(mask.mean()), group_horizon=bygroup)


def proposals(i, prev):
    opts = [dict(method="beta"),dict(method="nearest"),dict(method="geometry"),dict(method="geometry",scale=True),
            dict(method="distribution"),dict(method=prev["method"] if prev["method"] in ("geometry","distribution") else "geometry",precision=True),
            dict(method="distribution",local=True),dict(method="distribution",temperature=.5),
            dict(method=prev["method"] if prev["method"] in ("geometry","distribution") else "geometry",beta=.2),
            dict(method=prev["method"] if prev["method"] in ("geometry","distribution") else "geometry",snap=True)]
    return {**prev, **opts[i-1]}


def panels(phase):
    data = {name:human_split(name,phase) for name in ("cuomo","jerber")}
    for c in CONDITIONS:
        data[c]=wot_split(c,phase,False)
        if phase == "test":
            data[c+"_gaps"]=wot_split(c,phase,True)
    return data


def develop():
    data = panels("dev")
    def score(cfg):
        return {k:metrics(p,*p.predict(cfg))["rmse"] for k,p in data.items()}
    denom = score(BASE)
    incumbent, best, ledger = BASE, 1., []
    for i in range(1,11):
        cfg = proposals(i,incumbent)
        values = score(cfg)
        ratios = {k:v/denom[k] for k,v in values.items()}
        obj = (ratios["cuomo"]+ratios["jerber"]+np.mean([ratios[c] for c in CONDITIONS]))/3
        keep = bool(obj < best*.998)
        ledger.append(dict(round=i,parent=incumbent,proposal=cfg,rmse=values,objective=float(obj),previous=float(best),keep=keep))
        if keep: incumbent,best=cfg,obj
    write("development.json",dict(protocol=sha(OUT/"PROTOCOL.md"),code=sha(Path(__file__)),
         input={k:sha(v) for k,v in FILES.items()},denominators=denom,rounds=ledger,chosen=incumbent))


def confirm():
    dev = json.loads((OUT/"development.json").read_bytes())
    assert dev["protocol"]==sha(OUT/"PROTOCOL.md") and dev["code"]==sha(Path(__file__))
    assert dev["input"]=={k:sha(v) for k,v in FILES.items()}
    chosen = dev["chosen"]
    arms = {k:({"all":chosen,"known":chosen,"half":chosen,"late":chosen}[k],k,"actual",None)
            for k in ("all","known","half","late")}
    arms.update({m:({**BASE,"method":m},"all","actual",None) for m in ("midpoint","beta","nearest","geometry","distribution")})
    arms.update({d:(chosen,"all",d,None) for d in ("uniform","double")})
    arms.update({b:(chosen,"known","actual",b) for b in ("persist","reference")})
    scores = {}
    for k,p in panels("test").items():
        saved = dict(hours=p.hours,groups=p.groups,pairs=p.pairs,truth=p.x[:,p.pairs[:,1]],train_hours=p.model.times)
        scores[k] = {}
        for arm,(cfg,mask,dt,base) in arms.items():
            pred,time,missing=p.predict(cfg,mask,dt,base)
            scores[k][arm]=metrics(p,pred,time,missing)
            saved[arm],saved[arm+"_phase"],saved[arm+"_missing"]=pred,time,missing
        np.savez_compressed(OUT/(k+".npz"),**saved)
    write("test.json",dict(development=sha(OUT/"development.json"),scores=scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["development","test"])
    if parser.parse_args().stage == "development": develop()
    else: confirm()
