import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from conjunctive import ConjunctiveStudy, MARGINAL, sufficient_overlap, symmetric, whiten
from estimator import center_groups


def held_folds(groups):
    labels=sorted(set(groups))
    lookup={g:i%4 for i,g in enumerate(labels)}
    return np.array([lookup[g] for g in groups])


def nuisance(X,Y,train,test):
    a=X[train]; b=Y[train]
    coef,_,rank,_=np.linalg.lstsq(a,b,rcond=1e-8)
    if len(train)<=rank+3:
        raise ValueError("too few independent source units for origin controls")
    return Y[test]-X[test]@coef


def slope(a,b,ids,predict):
    # Nuisance residuals retain their empirical units; standardize with training rows only.
    center=a[ids].mean(axis=0)
    sd=np.maximum(a[ids].std(axis=0),.003)
    x=(a[ids]-center)/sd
    w=np.linalg.solve(x.T@x+4*np.eye(x.shape[1]),x.T@(b[ids]-b[ids].mean(0)))
    return b[ids].mean(0)+(predict-center)/sd@w


def check_interaction(origin,background,h,place,unit_group,est,mid,diff):
    center=lambda v:center_groups(v,unit_group)
    # A plate-level claim has one value per source; center over the cohort in that case.
    g=origin[:,0]-8.
    gbar=g-center(g)
    x=np.column_stack([g,g*g,g**3,origin[:,1]-.3,origin[:,2]-.3,g*gbar,
        g*np.log1p(h/24),g[:,None]*background,background,np.log1p(h/24)])
    X=np.column_stack([np.ones(len(g)),center(x)])
    z=mid@est
    Z=center(np.column_stack([z,z*g]))
    # All nuisance fits receive the same available origin basis.
    Y=np.column_stack([center(diff[:,None]),Z,center(np.column_stack([g**4,np.tanh(g)]))])
    outer=held_folds(place)
    if len(set(outer))<4:
        return dict(status="insufficient_groups",pass_gate=False)
    tab=[]
    try:
        for f in range(4):
            train=np.flatnonzero(outer!=f);test=np.flatnonzero(outer==f)
            hold=nuisance(X,Y,train,test)
            inn=held_folds(place[train])
            residual=np.zeros((len(train),Y.shape[1]))
            for j in np.unique(inn):
                v=np.flatnonzero(inn==j)
                residual[v]=nuisance(X,Y,train[inn!=j],train[v])
            tr=np.arange(len(residual))
            target=residual[:,0:1]
            pred0=np.full(len(test),target.mean())
            pred1=slope(residual[:,1:2],target,tr,hold[:,1:2])[:,0]
            pred2=slope(residual[:,1:3],target,tr,hold[:,1:3])[:,0]
            pred_origin=slope(residual[:,3:5],target,tr,hold[:,3:5])[:,0]
            observed=hold[:,0]
            tab.append([np.mean((observed-pred)**2) for pred in (pred0,pred1,pred2,pred_origin)])
    except ValueError:
        return dict(status="insufficient_sources_for_nuisance",pass_gate=False)
    losses=np.array(tab)
    avg=losses.mean(0)
    gain0=1-avg[2]/max(avg[0],1e-15)
    gain1=1-avg[2]/max(avg[1],1e-15)
    wins=int(np.sum((losses[:,2]<losses[:,0])&(losses[:,2]<losses[:,1])))
    # Require the conditional feature pair to also beat an equally many-feature origin expansion.
    ok=bool(gain0>=.02 and gain1>=.01 and wins>=3 and avg[2]<avg[3])
    return dict(status="scored",pass_gate=ok,gain_vs_origin=float(gain0),
        gain_vs_additive_state=float(gain1),joint_fold_wins=wins,mse_by_fold=losses.tolist())


class ConditionalStudy(ConjunctiveStudy):
    def projection(self,c,i,raw,forecast,baseline):
        old=super().projection(c,i,raw,forecast,baseline)
        p=self.p
        if self.info["status"]=="unknown":
            self.info["rescue"]=dict(status="unknown_at_target_level",pass_gate=False)
            return old
        plate_level=self.level=="plate_window"
        keys=p.g if plate_level else p.matched_unit
        half=p.half if plate_level else p.repeat_index
        mid=[];pred=[];effects=[];units=[];plates=[];x=[];line=[];hour=[]
        for key in np.unique(keys[i]):
            rows=i[keys[i]==key]
            mid.append([raw[rows[half[rows]==r]].mean(0) for r in (0,1)])
            pred.append(forecast[rows].mean(0))
            dy=p.y[rows[p.a[rows]==1]].mean()-p.y[rows[p.a[rows]==0]].mean()
            if plate_level:
                left=i[p.batch[i]!=p.batch[rows[0]]]
                b=self.common(tuple(left))[rows]
                dy-=float((b[:,1]-b[:,0]).mean())
            effects.append(dy)
            units.append("panel" if plate_level else p.g[rows[0]])
            plates.append(p.batch[rows[0]] if plate_level else p.g[rows[0]])
            x.append(p.x[rows].mean(0));line.append(p.lines[rows[0]]);hour.append(p.t[rows[0]])
        units=np.array(units)
        measures=np.array(mid)
        first,second=[center_groups(measures[:,k],units) for k in (0,1)]
        state=(first+second)/2
        W=whiten(state); z=state@W
        delta=center_groups(np.array(pred),units)@W
        n=len(z)
        P=symmetric((z.T@z-(z-delta).T@(z-delta))/n)
        R=symmetric((first@W).T@(second@W)/n)
        u,_=sufficient_overlap([P,R],MARGINAL[:2])
        if u.shape[1]!=1:
            check=dict(status="no_unique_predictable_reliable_direction",pass_gate=False)
        else:
            # m and m*x are then centered within source cohorts by the nuisance estimator.
            check=check_interaction(np.array(x),np.array(line),np.array(hour),np.array(plates),
                units,u[:,0],measures.mean(1)@W,np.array(effects))
        self.info["original_rank"]=self.info["rank"]
        self.info["rescue"]=check
        if self.info["rank"]==0 and check["pass_gate"]:
            self.info["rank"]=1
            self.info["status"]="qualified_conditional"
            return SimpleNamespace(std=np.ones(raw.shape[1]),basis=W@u,predict=None,repeat=None,sensitivity=None)
        return old
