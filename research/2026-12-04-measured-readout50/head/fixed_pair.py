"""Previously named Deguelin/YM155 pair. Hold both clones out of the functional fit."""
import json
import sys
from itertools import combinations

import numpy as np
import pyreadr
from experiment import HOME, AMP, BASE, working, dump
from readout import Panel, Fit, stage_reference


def run():
    sys.path.insert(0,str(AMP))
    from data import historical
    with working(AMP):
        b,tr,_,_=historical()
    groups=["C12","D13","D4","E2"]
    d=Panel("Busch",b.ids,b.prefix,b.start,b.middle,b.y,b.rep,b.acts)
    cfg=json.loads((HOME/"lock.json").read_text())["selected"]
    a0,a1=[list(d.actions).index(n) for n in ["Deguelin","YM155 (Sepantronium Bromide)"]]
    screen=pyreadr.read_r(str(BASE/"lcw_switch50_20261203.eNV2CA/panscreen.rds"))[None]
    screen=screen[(abs(screen.Dose.astype(float)-.1)<=1e-6)&(screen.Treatment=="Vemurafenib")]
    out=[]
    for c,e in combinations(groups,2):
        hold=np.array([list(d.ids).index(n) for n in [c,e]])
        train=np.setdiff1d(tr,hold)
        assert not set(train)&set(hold)
        f=Fit(d,train)
        xx,m,stage=d.start[hold],d.mid[hold],d.stage[hold]
        preds={"shared":stage_reference(f.y,stage,f.stages)}
        for k,lane in [("own","readout"),("origin","origin"),("same_observed","same_observed")]:
            preds[k]=f.predict(xx,m,stage,cfg[lane],lane)
        preds["swap"]=f.predict(xx,xx+(m-xx)[::-1],stage,cfg["readout"],"readout")
        initial=[]
        for name in [c,e]:
            t=screen[screen.CellLine==name].set_index("Name").Toxicity
            initial.append(float(t[d.actions[a0]]-t[d.actions[a1]]))
        out.append(dict(clones=[c,e],historical_development_fit=d.ids[train].tolist(),first=initial,
                        follow=(d.rep[hold,a0,:]-d.rep[hold,a1,:]).tolist(),
                        predicted={k:(v[:,a0]-v[:,a1]).tolist() for k,v in preds.items()}))
    dump("fixed_pair.json",out)


if __name__=="__main__":run()
