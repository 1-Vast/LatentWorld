"""Transfer single-drug rate edits to unseen simultaneous and ordered treatments."""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"drug"/"ecology"))
from composition import CALIBRATION, TIMES, coordinates, read, schedules
from unique_schedules import decision


def active(action):
    if action == 0:
        return []
    if action < 5:
        return [action]
    return [1, action-3]


class Operators:
    def __init__(self, fixed, kind, penalty, mix):
        self.kind = kind
        self.origin = np.nanmean(fixed[0],axis=0)
        tr=fixed[:-1,:,mix].reshape(-1,2)
        fut=fixed[1:,:,mix].reshape(-1,2)
        action=np.broadcast_to(np.arange(5)[None,:,None],(8,5,len(mix))).ravel()
        dt=np.broadcast_to(np.diff(TIMES)[:,None,None],(8,5,len(mix))).ravel()
        valid=np.isfinite(tr+fut).all(1)
        tr,fut,dt,action=tr[valid],fut[valid],dt[valid],action[valid]
        position=coordinates(tr)
        self.center=position.mean(0)
        self.scale=np.maximum(position.std(0),[.1,.05])
        rate=np.log(fut/tr)/dt[:,None]
        self.bounds=(rate.min(0),rate.max(0))
        self.coef=[]
        for label in range(2):
            X=np.stack([self.features(n, int(a),label) for n,a in zip(tr,action)])
            diag=np.ones(X.shape[1])*penalty
            diag[0]=1e-8
            self.coef.append(np.linalg.solve(X.T@X+np.diag(diag),X.T@rate[:,label]))

    def features(self,n,action,label):
        position=(coordinates(n)-self.center)/self.scale
        # One shared population-density and composition response for the lineage.
        # Drug main effects are free in every model, including the unedited channels.
        drug=np.zeros(4)
        for i in active(action):
            drug[i-1]=1.
        gate=drug.copy()
        if self.kind in ("aligned","swapped"):
            own=label if self.kind=="aligned" else 1-label
            if own==0:
                gate[1:]=0.
            else:
                gate[0]=0.
        elif self.kind in ("shared","constant"):
            gate[:]=0.
        if self.kind=="constant":
            position=np.zeros(2)
        return np.r_[1.,position,drug,(gate[:,None]*position).ravel()]

    def roll(self,path,indices=(0,1,2),mode="own",observed=None):
        n=self.origin[list(indices)].copy()
        for j,days in enumerate(np.diff(TIMES)):
            if j==4 and observed is not None:
                n=observed.copy()
            if j==4 and mode in ("swapped state","skip"):
                totals=n.sum(1)
                frac=coordinates(n)[:,1]
                frac=np.roll(frac,1) if mode=="swapped state" else coordinates(self.origin[list(indices)])[:,1]
                n=totals[:,None]*np.stack([1-frac,frac],axis=1)
            a=int(path[j//2])
            for _ in range(int(days)):
                for i in range(len(n)):
                    rate=np.array([self.features(n[i],a,k)@self.coef[k] for k in range(2)])
                    n[i]*=np.exp(np.clip(rate,*self.bounds))
        return n


def direct(fixed,paths,kind):
    n0=fixed[0].mean(0)
    g=np.log(fixed[::2]/fixed[0])
    pred=[]
    for path in paths:
        logn=np.zeros_like(n0)
        for j,action in enumerate(path):
            s,t=(j,j+1) if kind=="clock" else (3-j,4-j)
            delta=g[t]-g[s]
            logn+=delta[0]
            for a in active(action):
                logn+=delta[a]-delta[0]
        pred.append(n0*np.exp(logn))
    return np.stack(pred)


def evaluate(pred,counts,areas,banned):
    truth=np.log(counts[-1].sum(-1)/counts[0].sum(-1))
    area=np.log(areas[-1]/areas[0])
    z=np.log(pred.sum(2))
    target=np.log(counts[-1].sum(2))
    pairs=[[i,i+3] for i in (8,9,10,20,21,22) if i not in banned and i+3 not in banned]
    menus=[s for s in [[8,9,10],[14,17],[15,18],[16,19]] if not set(s).intersection(banned)]
    delta=np.asarray([z[i]-z[j]-(truth[i]-truth[j]) for i,j in pairs])
    return dict(combo_rmse=float(np.sqrt(np.nanmean((target[5:8]-z[5:8])**2))),
                sequence_rmse=float(np.sqrt(np.nanmean([(target[i]-z[i])**2 for i in range(8,26) if i not in banned]))),
                order_rmse=float(np.sqrt(np.nanmean(delta**2))),order=decision(pairs,z,truth),
                same_first=decision(menus,z,truth),area_order=decision(pairs,z,area))


def run():
    root=Path(__file__).resolve().parent.parent/"drug"/"ecology"
    exclusions=json.loads((root/"unique-scores.json").read_text())
    out,archive={},{}
    paths=schedules()
    for name in CALIBRATION:
        counts,area,_=read(root/"authors"/"Validation"/"_Excel",name)
        fixed=counts[:,:5]
        banned=[i-1 for i in exclusions[name]["excluded_one_based"]]
        pred={}; cfg={}
        for kind in ("aligned","swapped","dense","shared","constant"):
            # Hide one of the three seeded ratios for tuning. The origin of that ratio
            # is observed at time zero. All tuning endpoints are single drug or vehicle.
            losses=[]
            for penalty in (.3,3.,30.):
                errors=[]
                for i in range(3):
                    train=np.array([j for j in range(3) if i!=j],int)
                    op=Operators(fixed,kind,penalty,train)
                    v=np.stack([op.roll(path,[i])[0] for path in paths[:5]])
                    errors.append(np.nanmean((np.log(v)-np.log(fixed[-1,:,i]))**2))
                losses.append(np.mean(errors))
            cfg[kind]=(.3,3.,30.)[np.argmin(losses)]
            op=Operators(fixed,kind,cfg[kind],np.arange(3))
            pred[kind]=np.stack([op.roll(p) for p in paths])
            if kind=="aligned":
                for mode in ("swapped state","skip"):
                    pred[mode]=np.stack([op.roll(p,mode=mode) for p in paths])
                pred["measured restart"]=np.stack([op.roll(p,observed=counts[4,i]) for i,p in enumerate(paths)])
        for kind in ("clock","history"):
            pred[kind]=direct(fixed,paths,kind)
        pred["symmetric"]=np.sqrt(pred["clock"]*pred["history"])
        out[name]={"penalties":cfg,"excluded":banned,
                    "methods":{k:evaluate(v,counts,area,banned) for k,v in pred.items()}}
        archive[name+".truth"]=counts
        archive[name+".area"]=area
        for k,v in pred.items():
            archive[name+"."+k]=v
    np.savez_compressed("order-predictions.npz",**archive)
    Path("order.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    run()
