import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path("/root/autodl-tmp")
HOWARD = ROOT / "lcw_culture30_20261203.n3DUWt/rows.csv"
ORIGIN = ROOT / "lcw_origin30_20261203.yUxdyC"


def slope(t, y, at, width):
    idx = (t <= at) & (t >= at-width) & np.isfinite(y)
    if idx.sum() < 2:
        return np.nan
    return 24*np.polyfit(t[idx]-at, y[idx], 1)[0]


def load_rows():
    with HOWARD.open() as f:
        rows = list(csv.DictReader(f))
    data = np.load(ORIGIN/"trajectories.npz")
    t, v, wells = (data["Yang14d_"+k] for k in ("t", "v", "w"))
    panel = json.loads((ORIGIN/"panel.json").read_text())
    for r in panel:
        if r["plate"] != "Yang14d" or r["h"] < 300 or r["action"] < 0:
            continue
        j = list(wells).index(r["well"])
        y = np.log1p(v[:, j])
        o = np.flatnonzero(t <= 0)[-1]
        m = np.flatnonzero(t < r["h"]-2)[-1]
        e = np.argmin(np.abs(t-r["h"]-36))
        assert np.isclose(y[e]-y[o], r["end"])
        rows.append(dict(plate="Yang14d", line="MCF7", hour=r["h"], well=r["well"],
                         split="yang", a=r["action"], o=y[o], grow=slope(t,y,t[o],26),
                         short=slope(t,y,t[o],15), m=y[m]-y[o], mg=slope(t,y,t[m],26),
                         ms=slope(t,y,t[m],15), y=y[e]-y[o], protocol=r["group"]))
    return rows


class Panel:
    def __init__(self):
        rr = load_rows()
        def col(k, typ=str):
            return np.array([typ(r[k]) for r in rr])
        self.p, self.t, self.a, self.line, self.well = col("plate"), col("hour",float), col("a",int), col("line"), col("well")
        self.x = np.column_stack([col(k,float) for k in ("o","grow","short")])
        self.m = np.column_stack([col(k,float) for k in ("m","mg","ms")])
        self.y = col("y",float)
        self.g = np.array([p+"_"+str(h) for p,h in zip(self.p,self.t)])
        manifest = json.loads((ORIGIN/"inputs.json").read_text())
        self.batch = np.array([manifest[p]["batch"] for p in self.p])
        self.source = np.array(["yang" if s=="yang" else "serial" if s=="external" else "dev" for s in col("split")])
        assert np.isfinite(np.column_stack([self.x,self.m,self.y])).all()
        self.dev,self.serial,self.yang = (np.flatnonzero(self.source==s) for s in ("dev","serial","yang"))
        assert len(set(self.p[self.dev]))==6 and len(set(self.p[self.serial]))==3 and len(self.yang)==60
        self.lines = np.eye(len(set(self.line)))[np.unique(self.line,return_inverse=True)[1]]
        self.half = np.zeros(len(self.y),dtype=int)
        for g in np.unique(self.g):
            v = np.flatnonzero(self.g==g)
            for a in (0,1):
                ids = v[self.a[v]==a]
                order = sorted(ids,key=lambda i:hashlib.sha256((self.p[i]+self.well[i]).encode()).digest())
                self.half[order] = np.arange(len(order))%2

    def blocks(self,ids):
        return [ids[self.g[ids]==g] for g in np.unique(self.g[ids])]

    def weights(self,ids):
        w = np.ones(len(ids))
        for plate in np.unique(self.p[ids]):
            p = self.p[ids]==plate
            gs = np.unique(self.g[ids][p])
            for g in gs:
                for a in (0,1):
                    ix = (self.g[ids]==g) & (self.a[ids]==a)
                    w[ix] = 1/(max(1,ix.sum())*len(gs))
        return w/w.mean()
