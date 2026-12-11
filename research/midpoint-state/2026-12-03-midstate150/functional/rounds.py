import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from data import HOWARD, ORIGIN, Panel
from estimator import DEFAULT, Ridge, Study, cross


PHASES=[
    [("origins",1),("origins",2),("within",0.),("shape",2),("alpha",1.),("context",0.),
     ("quad",0.),("interaction",0.),("alpha",55.),("within",.85),("quad",.75),
     ("interaction",.8),("alpha",125.),("context",.15),("origins",3)],
    [("rank",1),("predict",0.),("reliable",0.),("rank",3),("scale",0.),("geom",.05),
     ("predict",2.),("reliable",1.25),("scale",1.5),("geom",1.),("predict",.15),
     ("reliable",3.),("rank",2),("scale",.35),("geom",.4)],
    [("sensitive",0.),("teacher",0.),("teacher",.97),("sensitive",3.),
     ("align",0.),("shrink",.2),("teacher",.7),("sensitive",.12),("align",.8),
     ("readout",1.),("shrink",1.2),("teacher",.2),("readout",65.),("sensitive",7.),("align",.5)],
    [("modulate",0.),("origin_cross",0.),("timing",0.),("readout_state",0.),
     ("nonlinear",0.),("origin_cross",.8),("modulate",.8),("readout_state",.8),
     ("timing",.8),("nonlinear",.85),("clip",.8),("readout",180.),
     ("within_state",0.),("within_state",.8),("clip",1.6)],
    [("shift",0.),("shift",.9),("strength",.3),("strength",1.25),("teacher",.55),
     ("align",.95),("shrink",.06),("shrink",.4),("shift",2.5),("alpha",230.),
     ("readout",350.),("strength",.12),("clip",.45),("nonlinear",.55),("within_state",.95)]
]


def groups(p,i,yp):
    records=[]
    for v in p.blocks(i):
        idx=[v[p.a[v]==a] for a in (0,1)]
        assert min(map(len,idx))>0
        truth=float(p.y[idx[1]].mean()-p.y[idx[0]].mean())
        contrast=float((yp[v,1]-yp[v,0]).mean())
        mse=float(np.mean([np.mean((yp[j,a]-p.y[j])**2) for a,j in enumerate(idx)]))
        records.append(dict(plate=p.p[v[0]],window=float(p.t[v[0]]),n=[len(j) for j in idx],
                            observed=truth,estimate=contrast,contrast_sq=(truth-contrast)**2,
                            factual_sq=mse,loss=abs(truth) if np.signbit(contrast)!=np.signbit(truth) else 0.,
                            hit=float(np.signbit(contrast)==np.signbit(truth))))
    return records


def summarize(records):
    plates=sorted({r["plate"] for r in records})
    avg={k:float(np.mean([np.mean([r[k] for r in records if r["plate"]==p]) for p in plates]))
         for k in ("contrast_sq","factual_sq","loss","hit")}
    return dict(objective=avg["contrast_sq"]+.15*avg["factual_sq"], contrast_rmse=np.sqrt(avg["contrast_sq"]),
                factual_rmse=np.sqrt(avg["factual_sq"]),regret=avg["loss"],hit=avg["hit"],plates=len(plates),windows=len(records))


def native(o,c,train):
    return o.fit(c,train).open


def direct(o,config,train):
    p=o.p
    # The reference uses exactly the world fold's training rows and conditions.
    b=o.common(tuple(train))
    s,h,gain,ridge,kernel=config
    q=np.column_stack([o.x,o.within])
    if s>=1:
        q=np.column_stack([q,o.x**2,cross(o.x,p.lines)])
    if s>=2:
        q=np.column_stack([q,cross(o.x,o.t),cross(o.within,o.t),np.tanh(o.within)])
    if s==3:
        q=np.column_stack([q,cross(o.x,o.within),cross(o.within,p.lines)])
    q=np.column_stack([q,o.context, h*p.lines*o.t**2])
    pred=b.copy()
    for a in (0,1):
        i=train[p.a[train]==a]
        w=p.weights(i)
        y=p.y[i]-b[i,a]
        if kernel:
            mu=q[i].mean(axis=0)
            sd=np.maximum(q[i].std(axis=0),.1)
            x=(q-mu)/sd
            k=np.exp(-cdist(x[i],x[i],"sqeuclidean")*kernel/x.shape[1])
            alpha=solve(k+np.diag(ridge/w),y,assume_a="pos")
            out=np.exp(-cdist(x,x[i],"sqeuclidean")*kernel/x.shape[1])@alpha
        else:
            out=Ridge(q[i],y,w,ridge)(q)
        pred[:,a]+=gain*out
    return pred


def cv(o,config,runner):
    p=o.p
    pred=np.zeros((len(p.y),2))
    for b in sorted(set(p.batch[p.dev])):
        ids=p.dev[p.batch[p.dev]!=b]
        val=p.dev[p.batch[p.dev]==b]
        pred[val]=runner(o,config,ids)[val]
    return summarize(groups(p,p.dev,pred)),pred[p.dev]


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def run():
    p=Panel()
    o=Study(p)
    c=DEFAULT.copy()
    score,pred=cv(o,c,native)
    start=score
    logs=[]
    spent=[]
    alternatives=[]
    seen={tuple(sorted(c.items()))}
    for phase,props in enumerate(PHASES,1):
        for k,v in props:
            parent=c.copy()
            candidate={**c,k:v}
            # If a parent's current settings null a proposed direction, move the
            # readout ridge along a specified fallback path. Log both attempts.
            for attempt in range(25):
                fp=tuple(sorted(candidate.items()))
                if fp not in seen:
                    s,y=cv(o,candidate,native)
                    diff=float(np.max(np.abs(y-pred)))
                    seen.add(fp)
                    if diff>1e-8:
                        break
                alternatives.append([len(logs)+1,k,v,attempt])
                candidate["readout"]=DEFAULT["readout"]*(1.073**(len(logs)+1+attempt))
            else:
                raise RuntimeError("no unique development comparison")
            accept=s["objective"]<score["objective"]-1e-12
            logs.append(dict(round=len(logs)+1,phase=phase,proposal=[k,v],parent=parent,candidate=candidate,
                             before=score,trial=s,change=diff,accepted=bool(accept)))
            spent.append(y)
            if accept: c,score,pred=candidate,s,y
    assert len(logs)==75
    # 1-D to cubic features, ridge and Gaussian kernel; every item is a dev evaluation.
    direct_grid=[]
    for s in range(4):
        for f in [.25,.65,1.0]:
            for lam in [2.,15.,100.,350.]:
                direct_grid.append((s,s%2,f,lam,0.))
    for s in range(3):
        for length in [.2,.7,2.]:
            for lam in [.1,1.,8.]:
                direct_grid.append((s,1,1.,lam,length))
    assert len(direct_grid)==75
    dlogs=[]
    dp=[]
    for params in direct_grid:
        s,y=cv(o,params,direct)
        dlogs.append(dict(candidate=params,score=s))
        dp.append(y)
    best=min(dlogs,key=lambda j:j["score"]["objective"])
    evidence=dict(world=c,direct=best,start=start,final=score,rounds=logs,direct_rounds=dlogs,
                  skipped_proposals=alternatives,studies=dict(development_batches=len(set(p.batch[p.dev])),
                  development_plates=len(set(p.p[p.dev])),dev_rows=len(p.dev),holdout_plates=3,
                  long_horizon_plates=1),hashes={str(k):sha(k) for k in
                  ["PROTOCOL.md","rounds.py","estimator.py","geometry.py","data.py",HOWARD,ORIGIN/"trajectories.npz",ORIGIN/"panel.json"]})
    Path("frozen.json").write_text(json.dumps(evidence,indent=2))
    np.savez_compressed("development-predictions.npz",world=spent,direct=dp,rows=p.dev)
    print("accepted",sum(r["accepted"] for r in logs),"start",start,"last",score,"direct",best,flush=True)


if __name__=="__main__":
    run()
