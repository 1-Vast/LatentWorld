"""Train a duration-only comparator on shuffled adjacent matches, with no stage, epoch or clone identity."""
import json
from pathlib import Path
import numpy as np
from experiment import rmse
from panels import panels
from time_adapter import fit_clock
ROOT=Path(__file__).resolve().parent


def evaluate(p):
    train=p.fit.astype(float);x=p.test.astype(float);t=p.times.astype(float)
    left=train[:,:-1].reshape(-1,x.shape[-1]);right=train[:,1:].reshape(left.shape)
    dt=np.tile(np.diff(t),len(train))
    rng=np.random.default_rng(19);seq=rng.permutation(len(dt))
    model=fit_clock(left[seq],elapsed_pairs=(left[seq],right[seq],dt[seq]))
    model.save(ROOT/"weights"/(p.key+"_elapsed.npz"))
    perm=right.copy()
    for i in range(train.shape[1]-1):
        sel=np.arange(i,len(dt),train.shape[1]-1)
        perm[sel]=right[np.roll(sel,1)]
    bad=fit_clock(left[seq],elapsed_pairs=(left[seq],perm[seq],dt[seq]))
    bad.save(ROOT/"weights"/(p.key+"_elapsed_wrong.npz"))
    pairs=[(i,j) for i in range(len(t)) for j in range(i+1,min(i+5,len(t)))]
    truth=x[:,[j for i,j in pairs]]
    pred={}
    drift=(right-left).sum(0)/dt.sum()
    for arm in ["state","mean_velocity","unmatched"]:
        values=[]
        for i,j in pairs:
            h=t[j]-t[i]
            if arm=="mean_velocity":y=x[:,i]+h*drift
            else:y=(model if arm=="state" else bad).advance(x[:,i],h,"day")
            values.append(y)
        pred[arm]=np.stack(values,1)
    q=x[:,0];h=t[-1]-t[0];ref=model.advance(q,h,"day")
    test=model.advance(model.advance(q,.4*h,"day"),.6*h,"day")
    shifted=fit_clock(left[seq],unit="hour",elapsed_pairs=(left[seq],right[seq],24*dt[seq]))
    error=float(max(abs(ref-test).max(),abs(ref-shifted.advance(q,24*h,"hour")).max()))
    assert error<1e-7
    np.savez_compressed(ROOT/"predictions"/(p.key+"_elapsed.npz"),truth=truth,pairs=pairs,group=p.group,**pred)
    return dict(scores={k:rmse(v,truth,p.group,pairs) for k,v in pred.items()},identities=len(train),checks=error)


if __name__=="__main__":
    (ROOT/"elapsed.json").write_text(json.dumps({p.key:evaluate(p) for p in panels()},indent=2))
