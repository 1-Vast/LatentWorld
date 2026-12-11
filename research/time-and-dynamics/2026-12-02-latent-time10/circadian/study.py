"""Forecast twice from one blood RNA sample, retaining a rotating phase and an RNA residual."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CLOCK=(.03,.3,3.,30.)
HALF=(4.,12.,48.)
DIRECT=(.03,.3,3.)


def harmonic(t):
    a=np.asarray(t)*np.pi/12.
    return np.stack([np.cos(a),np.sin(a)],axis=-1)


def rotate(q,h):
    a,b=harmonic(h).T
    return np.column_stack([q[:,0]*a-q[:,1]*b,q[:,0]*b+q[:,1]*a])


def group_weight(g):
    _,i,c=np.unique(g,return_inverse=True,return_counts=True)
    w=1./c[i]
    return w/w.sum()


def ridge(x,y,ids,alpha):
    w=group_weight(ids)
    m=w@x
    intercept=w@y
    z=x-m
    gram=z.T@(w[:,None]*z)
    coef=np.linalg.solve(gram+alpha*max(float(gram.trace())/len(gram),1e-10)*np.eye(len(gram)),
                         z.T@(w[:,None]*(y-intercept)))
    return lambda query:(query-m)@coef+intercept


def queries(meta,allowed,steps):
    a=[]; b=[]; h=[]; h2=[]
    for uid in sorted(set(meta["ids"][allowed])):
        ix=np.flatnonzero(allowed & (meta["ids"]==uid))
        order=sorted(ix,key=lambda k:int(meta["accession"][k][3:]))
        gap=np.diff(meta["local"][order])%24
        expected=3 if meta["study"][order[0]]=="TrTe" else 4
        for i in range(len(order)-steps):
            durations=gap[i:i+steps]
            if np.all(np.abs(durations-expected)<=.75):
                a.append(order[i]); b.append(order[i+steps]); h.append(durations[0]); h2.append(durations[1] if steps==2 else 0.)
    return np.array(a),np.array(b),np.array(h),np.array(h2)


def score(y,pred,ids):
    error=np.sqrt(np.nanmean((y-pred)**2,axis=1))
    groups={str(g):float(np.mean(error[ids==g])) for g in np.unique(ids)}
    return float(np.mean(list(groups.values()))),groups


def baseline_features(origin,q,h):
    # All methods have the current expression, the initial phase and known hours.
    return np.column_stack([origin,q,rotate(q,h),h/6.,origin*h[:,None]/6.])


def experiment(src,out):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(src) as inp: d={k:inp[k] for k in inp.files}
    X=d["rna"].astype(float)
    ids=d["ids"]
    trainstudy=d["study"]=="TrTe"
    hsh=lambda s:hashlib.sha256(s.encode()).digest()
    ordered=sorted(set(ids[trainstudy]),key=lambda g:hsh("time10-circ/"+g))
    dev=trainstudy & np.isin(ids,ordered[::5])
    tr=trainstudy & ~dev
    te=~trainstudy
    assert not set(ids[te]) & set(ids[tr|dev])
    trclock=tr & np.isfinite(d["phase"])
    train_genes=np.isfinite(X[tr]).all(0)
    ix=np.flatnonzero(train_genes)
    a=X[trclock][:,ix].copy()
    phase=harmonic(d["phase"][trclock])
    for g in np.unique(ids[trclock]):
        j=ids[trclock]==g
        a[j]-=a[j].mean(0)
        phase[j]-=phase[j].mean(0)
    fitted=phase@np.linalg.lstsq(phase,a,rcond=None)[0]
    amplitude=(fitted**2).sum(0)/np.maximum((a**2).sum(0),1e-12)
    clockidx=ix[np.argsort(-amplitude,kind="stable")[:128]]
    neutral=sorted(ix,key=lambda k:hsh("time10-target/"+d["genes"][k]))[:64]
    panels={"hash64":np.array(neutral),"rhythmic64":clockidx[:64]}
    source=X[:,clockidx]
    center=source[tr].mean(0)
    clockinput=(np.where(np.isfinite(source),source,center)-center)/np.maximum(source[tr].std(0),.015)
    truetime=harmonic(d["phase"])
    clock=[]
    for alpha in CLOCK:
        read=ridge(clockinput[trclock],truetime[trclock],ids[trclock],alpha)
        q=read(clockinput)
        q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-10)
        clock.append(q)
    trq=[queries(d,tr,s) for s in (1,2)]
    fit_a,fit_b,fit_h1,fit_h2=[np.concatenate(v) for v in zip(*trq)]
    fit_h=fit_h1+fit_h2
    dv=queries(d,dev,2)
    ts=queries(d,te,2)
    frozen={}; prepared={}
    for name,cols in panels.items():
        target=X[:,cols]
        avg=group_weight(ids[tr])@target[tr]
        origin=np.where(np.isfinite(target),target,avg)
        ref=ridge(truetime[trclock],target[trclock],ids[trclock],1e-7)
        def regress(q,alpha,origin=origin,target=target):
            z=baseline_features(origin[fit_a],q[fit_a],fit_h)
            return ridge(z,target[fit_b]-origin[fit_a],ids[fit_a],alpha)
        def state_pred(origin,q,dt,half,ref=ref):
            return ref(rotate(q,dt))+(origin-ref(q))*np.exp2(-dt[:,None]/half)
        devscore={"world":[],"direct":[]}
        a,b,h1,h2=dv; dt=h1+h2
        for j,q in enumerate(clock):
            for reg in range(3):
                pred=state_pred(origin[a],q[a],dt,HALF[reg])
                dr=origin[a]+regress(q,DIRECT[reg])(baseline_features(origin[a],q[a],dt))
                for lab,arr in (("world",pred),("direct",dr)):
                    devscore[lab].append(score(target[b],arr,ids[a])[0])
        chosen={k:int(np.argmin(scores)) for k,scores in devscore.items()}
        frozen[name]=dict(index=chosen,grid=devscore)
        prepared[name]=(origin,target,ref,avg,regress,state_pred)
    (out/"frozen.json").write_text(json.dumps(frozen,indent=2,allow_nan=False))
    summary={}
    for name,cols in panels.items():
        origin,target,ref,avg,regress,state_pred=prepared[name]
        a,b,h1,h2=ts; dt=h1+h2
        wi,wj=divmod(frozen[name]["index"]["world"],3)
        di,dj=divmod(frozen[name]["index"]["direct"],3)
        q=clock[wi][a]; half=HALF[wj]
        r=(origin[a]-ref(q))*np.exp2(-h1[:,None]/half)
        midq=rotate(q,h1)
        futureq=rotate(midq,h2)
        end=ref(futureq)+r*np.exp2(-h2[:,None]/half)
        single=state_pred(origin[a],q,dt,half)
        np.testing.assert_allclose(end,single,atol=1e-13,rtol=1e-13)
        sub=np.argmin(frozen[name]["grid"]["direct"][wi*3:wi*3+3])
        static=ref(q)+(origin[a]-ref(q))*np.exp2(-dt[:,None]/half)
        params=regress(clock[di],DIRECT[dj]); matched=regress(clock[wi],DIRECT[sub])
        preds=dict(world=end,closed_form=single,direct=origin[a]+params(baseline_features(origin[a],clock[di][a],dt)),
                   matched_direct=origin[a]+matched(baseline_features(origin[a],q,dt)),persistence=origin[a],
                   common=np.broadcast_to(avg,end.shape),phase_only=ref(futureq),frozen_phase=static)
        ok=np.isfinite(d["phase"][a])
        err=abs((np.arctan2(q[ok,1],q[ok,0])*12/np.pi-d["phase"][a[ok]]+12)%24-12)
        v=score(err[:,None],np.zeros((len(err),1)),ids[a][ok])[0]
        oracle=state_pred(origin[a][ok],truetime[a][ok],dt[ok],half)
        scores={k:score(target[b],pr,ids[a]) for k,pr in preds.items()}
        summary[name]=dict(world_clock=CLOCK[wi],half=half,direct_clock=CLOCK[di],direct_ridge=DIRECT[dj],
            phase_mae_hours=v,phase_valid_queries=int(ok.sum()),oracle_matched=score(target[b][ok],oracle,ids[a][ok])[0],
            world_on_oracle_subset=score(target[b][ok],end[ok],ids[a][ok])[0],scores={k:z[0] for k,z in scores.items()},
            by_subject={k:z[1] for k,z in scores.items()},test_gene_support=int(np.isfinite(target[b]).sum(1).min()),
            n_test=len(a),n_test_subject=len(set(ids[a])),n_fit_subject=len(set(ids[tr])),n_dev_subject=len(set(ids[dev])))
        np.savez_compressed(out/(name+".npz"),src=a,dst=b,dt1=h1,dt2=h2,group=ids[a],target=target[b],
                            columns=cols,clock_columns=clockidx,phase=q,actual_phase=d["phase"][a],**preds)
    (out/"scores.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps({n:v["scores"] for n,v in summary.items()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    experiment(args.panel,args.out)
