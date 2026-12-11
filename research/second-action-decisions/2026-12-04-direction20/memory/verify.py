"""Re-score from source RNA; audit frozen inference, invariance and exact risk algebra."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from experiment import DATA,Regressor,Study,correction,predict,weights


def audit(root,study):
    d=dict(np.load(DATA/(study+".npz")))
    ref=json.loads((root/"primary"/(study+".json")).read_text())
    extra=json.loads((root/"strong"/(study+".json")).read_text())
    eq,nscore,max_score=0,0,0.
    poison,replay,folded,liftmax,reparameter,middle_eps=0.,0.,0.,0.,0.,0.
    energy=[]
    for f in range(5):
        archive=dict(np.load(root/"primary"/f"{study}-{f}.npz"))
        cloned=dict(np.load(root/"replay"/f"{study}-{f}.npz"))
        for key,v in archive.items():
            assert np.array_equal(v,cloned[key])
            eq+=1
        with (root/"primary"/f"{study}-{f}-weights.pkl").open("rb") as file:
            models,selected=pickle.load(file)
        te, tr=archive["test"],archive["train"]
        for entries,book,source in ((archive,ref,"primary"),
                                    (dict(np.load(root/"strong"/f"{study}-{f}.npz")),extra,"strong")):
            labels=d["full"][te,2]
            assert np.array_equal(labels,entries["truth"])
            for n,groups in book["groups"].items():
                if source=="primary" and n.endswith("swaps"):
                    arr=entries["aux_"+n]
                else:
                    arr=entries[n]
                for g in np.unique(d["culture"][te]):
                    mask=d["culture"][te]==g
                    v=arr[mask]
                    score=np.sqrt(np.mean(v if v.ndim==1 else (v-labels[mask])**2))
                    max_score=max(max_score,abs(float(score)-groups[str(g)]))
                    nscore+=1
        for name in ("risk","robust"):
            _,_,r,a,kind=selected[name]
            fit=models[a,kind]
            b,s,_=predict(fit,d["full"][te,0].astype(float))
            p=correction(fit,name,r)
            replay=max(replay,float(np.max(abs(b+s@p-archive[name]))))
            # The entire forecast is an exact origin-only function for a fixed schedule.
            w=fit["head"]
            _,m,_=np.split(w.coef,3,axis=1)
            gamma=(fit["head"].my[d["full"].shape[2]:2*d["full"].shape[2]]-fit["common"])@fit["matrix"]@p
            delta=w.kernel((d["full"][te,0]-w.center)/w.scale)@(m@fit["matrix"]@p)+gamma
            folded=max(folded,float(np.max(np.abs(b+delta-archive[name]))))
            q=np.linalg.qr(np.random.default_rng(119+f).normal(size=(p.shape[0],p.shape[1])))[0]
            reparameter=max(reparameter,float(np.max(abs((s@q)@(q.T@p@q)@q.T - s@p))))
            # Lift only along readout-visible genes with our previously fixed tolerance.
            inv=np.linalg.pinv(fit["matrix"],rcond=1e-8)
            projected=s@p
            lift=projected@inv
            liftmax=max(liftmax,float(np.max(abs(lift@fit["matrix"]-projected))))
            origin=fit["head"](d["full"][te,0])
            h=np.split(origin,3,axis=1)[1]-fit["common"]
            energy.extend((np.linalg.norm(lift,axis=1)/np.maximum(np.linalg.norm(h,axis=1),1e-12)).tolist())
            wgt=weights(d["culture"][tr])
            so,er=fit["train_oof_s"],fit["train_oof_e"]
            base=np.mean(er**2,axis=1);written=np.mean((er-so@p)**2,axis=1)
            a1=so.T@(wgt[:,None]*er)
            gain_mat=a1+a1.T-so.T@(wgt[:,None]*so)
            middle_eps=max(middle_eps,abs(wgt@(base-written)-np.trace(p@gain_mat)/p.shape[0]))
            changed=dict(d);changed["full"]=d["full"].copy()
            changed["full"][te,1:]=-91.
            new=Study(changed,a,kind).prepare(tr,701+f)
            b2,s2,_=predict(new,changed["full"][te,0])
            poison=max(poison,float(np.max(abs(b2+s2@correction(new,name,r)-archive[name]))))
    assert max(max_score,poison,replay,folded,liftmax,reparameter,middle_eps)<1e-8
    rng=np.random.default_rng(770)
    contrasts={}
    for label,cand,zero,swap in (("main","risk","risk_zero","risk_swaps"),("robust","robust","robust_zero","robust_swaps"),
                                ("strong_main","risk","direct","risk_swap"),("strong_robust","robust","direct","robust_swap")):
        book=extra if label.startswith("strong") else ref
        a=book["groups"][cand]
        c=np.array([a[g] for g in sorted(a)])
        contrast={}
        for comparison in (zero,swap):
            v=c-np.array([book["groups"][comparison][g] for g in sorted(a)])
            sampled=v[rng.integers(0,len(c),(10000,len(c)))].mean(1)
            contrast[comparison]={"wins":int((v< -1e-10).sum()),"ties":int((abs(v)<=1e-10).sum()),
                        "paired_mean":float(v.mean()),"ci_descriptive":np.quantile(sampled,[.025,.975]).tolist()}
        contrasts[label]=contrast
    return dict(repeat_arrays=eq,source_group_scores=nscore,max_score_difference=max_score,poison_delta=poison,
                replay_delta=replay,origin_only_delta=folded,lift_projection_delta=liftmax,rotation_delta=reparameter,
                empirical_trace_delta=middle_eps,max_lift_norm_ratio=max(energy),contrasts=contrasts)


if __name__=="__main__":
    root=Path(sys.argv[1])
    result={s:audit(root,s) for s in ("cuomo","jerber")}
    (root/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False))
