"""Sharp signed linear-readout bounds on a displaced ball intersected with a partial ray."""
import hashlib
import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


SOURCE=Path("/root/autodl-tmp/lcw_stage2_direction100_20261204/raw/chla.pkl")


def ridge(x,y,q):
    mu,bar=x.mean(0),y.mean(0)
    z=x-mu
    gram=z@z.T
    beta=z.T@np.linalg.solve(gram+max(np.trace(gram)/len(z),1e-7)*np.eye(len(z)),y-bar)
    return bar+(q-mu)@beta,beta


def affine_fit(x,m,y,tr,test):
    raw=m-x
    cols=np.argsort(-raw[tr].var(0),kind="stable")[:32]
    common=raw[tr][:,cols].mean(0)
    den=np.maximum(raw[tr][:,cols].std(0),.2)
    z=(raw[:,cols]-common)/den
    visible=x[:,cols]/np.maximum(x[tr][:,cols].std(0),.2)
    h,_=ridge(visible[tr],z[tr],visible[test])
    _,beta= ridge(z[tr],y[tr],z[test])
    return cols,den,common,z,visible,h,float(y[tr].mean()),beta


def bound(h,r,c,b,direction,scale=None):
    if direction is None:
        return [float(b+h@c-r*np.linalg.norm(c)),float(b+h@c+r*np.linalg.norm(c))]
    q=direction/np.linalg.norm(direction)
    m=len(q); sq=h[:m]@q
    perpendicular=h[:m]-sq*q
    rad2=r*r-perpendicular@perpendicular
    if rad2 < -1e-10: return None
    rad=np.sqrt(max(0.,rad2))
    lower=max(0.,sq-rad); upper=sq+rad
    if scale is not None:
        lower=max(lower,scale);upper=min(upper,scale)
    if lower>upper+1e-10:return None
    alpha=c[:m]@q
    beta=np.linalg.norm(c[m:])
    offset=b+h[m:]@c[m:]
    def support(sign):
        a=sign*alpha
        norm=np.hypot(a,beta)
        s=np.clip(sq+rad*a/max(norm,1e-12),lower,upper)
        return sign*offset+a*s+beta*np.sqrt(max(0.,rad2-(s-sq)**2))
    return [float(-support(-1)),float(support(1))]


def main(root):
    e=pickle.load(open(SOURCE,"rb"))
    ix=np.flatnonzero(e.paired&(np.array(e.stage)=="vdc3"))
    ids=np.asarray(e.ids)[ix].astype(str)
    pair=[e.acts["low"].index(n) for n in ("PFI-4","FX-11")]
    rep=e.reps["low"][ix]
    y=(rep[:,pair[0]]-rep[:,pair[1]]).mean(1)
    wins=rep.argmax(1)
    top=(wins==wins[:,:1]).all(1)&(np.isclose(rep,rep.max(1,keepdims=True),atol=1e-10,rtol=0).sum(1)==1).all(1)
    x=e.start[ix].astype(float);m=e.mid[ix].astype(float)
    rows=[];pairsets=[]
    for fold,(i,j) in enumerate(combinations(range(len(ix)),2)):
        test=np.array([i,j]);tr=np.setdiff1d(np.arange(len(ix)),test)
        cols,den,common,z,vis,h,b,c=affine_fit(x,m,y,tr,test)
        errors=[];readout_errors=[]
        for g in tr:
            fit=tr[tr!=g]
            hh,_=ridge(vis[fit],z[fit],vis[g:g+1])
            errors.append(float(np.linalg.norm(z[g]-hh[0])))
            _,_,_,inner_z,_,_,base,beta=affine_fit(x,m,y,fit,np.array([g]))
            readout_errors.append(abs(float(y[g]-base-inner_z[g]@beta)))
        radius=max(errors); epsilon=max(readout_errors)
        stable=bool(top[i] and top[j] and set(wins[[i,j],0])==set(pair))
        pairsets.append(dict(fold=fold,pair=list(ids[test]),stable_full_menu=stable,opposite=bool(y[i]*y[j]<0)))
        np.savez_compressed(root/f"weights-{fold}.npz",index=cols,scale=den,reference=common,train=tr,test=test,
                           beta=c,base=b,direction_radius=radius,readout_error=epsilon,origin_train=vis[tr],
                           innovation_train=z[tr],origin_scale=np.maximum(x[tr][:,cols].std(0),.2))
        for k,t in enumerate(test):
            q_true=z[t,:8]; q_hat=h[k,:8]
            directions={"ball":(None,None),"proxy":(q_hat,None),"measured":(q_true,None),
                        "measured_scale":(q_true,float(np.linalg.norm(q_true)))}
            for name,(q,scale) in directions.items():
                assert q is None or np.linalg.norm(q)>1e-10
                interval=bound(h[k],radius,c,b,q,scale)
                inball=np.linalg.norm(z[t]-h[k])<=radius+1e-9
                proj=q_true@(q/np.linalg.norm(q)) if q is not None else 0.
                onray=q is None or (np.linalg.norm(q_true-proj*q/np.linalg.norm(q))<1e-8 and proj>=-1e-9)
                old=float(b+c@h[k]); measured_score=float(b+c@z[t])
                rows.append(dict(fold=fold,origin=ids[t],method=name,truth=float(y[t]),radius=radius,epsilon=epsilon,
                            stable_menu=stable,point=old,measured_point=measured_score,common=b,
                            angle_cos=float(q_true@q_hat/(np.linalg.norm(q_true)*np.linalg.norm(q_hat))),
                            feasible_true=bool(inball and onray),in_ball=bool(inball),on_ray=bool(onray),
                            interval=interval))
                if interval and inball and onray:
                    assert interval[0]-1e-7<=measured_score<=interval[1]+1e-7
    def evaluate(method,spread):
        filtered=[v for v in rows if v["method"]==method]; certified=[]; correct=[];contains=[]
        widths=[]
        for row in filtered:
            gap=row["epsilon"] if spread else 0
            if row["interval"] is None:
                certified.append(False);correct.append(False);contains.append(False)
                continue
            l,r=row["interval"];l-=gap;r+=gap;widths.append(r-l)
            decision=int(l>0)-int(r<0)
            certified.append(bool(decision));correct.append(bool(decision*row["truth"]>0));contains.append(l<=row["truth"]<=r)
        ok=np.array(correct).reshape(-1,2).all(1)
        mask=np.array([v["stable_full_menu"] for v in pairsets])
        return dict(rows=len(filtered),empty=sum(v["interval"] is None for v in filtered),covered_decisions=sum(certified),
                    correct_decisions=sum(correct),fully_supported_truth=sum(v["feasible_true"] for v in filtered),
                    functional_margin_coverage=sum(contains),mean_width=float(np.mean(widths)) if widths else None,
                    strict_8=int(ok[mask].sum()),strict_other=int(ok[np.array([v["opposite"] for v in pairsets])].sum()))
    labels=["ball","proxy","measured","measured_scale"]
    points={}
    for n in ("common","point","measured_point"):
        right=np.array([v[n]*v["truth"]>0 for v in rows if v["method"]=="ball"]).reshape(-1,2)
        points[n]=dict(sign_correct=int(right.sum()),strict_eight=int(right[[v["stable_full_menu"] for v in pairsets]].all(1).sum()))
    assert sum(p["stable_full_menu"] for p in pairsets)==8
    summary=dict(sha=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),truth=dict(zip(ids,y)),
                 point_comparators=points,score={n:evaluate(n,False) for n in labels},
                 score_with_readout_error={n:evaluate(n,True) for n in labels},
                 median_proxy_cosine=float(np.median([v["angle_cos"] for v in rows])),pairs=pairsets)
    (root/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (root/"per_query.json").write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=="__main__":
    main(Path(sys.argv[1]))
