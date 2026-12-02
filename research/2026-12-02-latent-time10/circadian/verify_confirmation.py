"""Reconstruct TimeMachine V3 sample ordering, panels and held predictions from raw RData."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pyreadr
from verify import cart, cyclic, individual, ridge, time_pairs


def main(args):
    pack=pyreadr.read_r(str(args.source))
    meta=pack["all.meta"]
    keep=((meta.study=="V3")&(meta.cond==0))|(meta.study.isin(["V1","TrTe"])&(meta.cond==1))
    meta=meta.loc[keep]
    s=meta.samp.to_numpy(str); group=np.array([z.split(".",1)[0] for z in meta.ID.to_numpy(str)])
    study=meta.study.to_numpy(str); times=meta.LocalTime.to_numpy(float); phase=meta.CPhrs.to_numpy(float)
    measured=pack["all.expr"]
    names=measured.index.to_numpy(str); values=[]
    for name in s:
        v=measured[name].to_numpy(float); f=np.isfinite(v)
        _,i,count=np.unique(v[f],return_inverse=True,return_counts=True)
        z=np.full(len(v),np.nan,dtype="f4");z[f]=((np.cumsum(count)-count/2)/f.sum())[i]
        values.append(z)
    X=np.array(values,dtype=float);del pack,measured,values
    seen=set(group[study=="TrTe"]); v1=set(group[study=="V1"]); v3=set(group[study=="V3"])
    assert not seen&v1 and not seen&v3 and not v1&v3
    hh=lambda x:hashlib.sha256(x.encode()).digest()
    dev=set(sorted(seen,key=lambda uid:hh("time10-circ/"+uid))[::5]); fit=seen-dev
    train=np.isin(group,list(fit)); timed=train&np.isfinite(phase)
    columns=np.flatnonzero(np.isfinite(X[train]).all(0)); a=X[timed][:,columns].copy(); b=cart(cyclic(phase[timed]))
    for uid in fit:
        f=group[timed]==uid
        if f.any():
            a[f]-=a[f].mean(0); b[f]-=b[f].mean(0)
    ortho=np.linalg.qr(b)[0]; rate=((ortho.T@a)**2).sum(0)/np.maximum(1e-12,(a*a).sum(0))
    clocks=columns[np.argsort(-rate,kind="stable")[:128]]
    views={"hash64":sorted(columns,key=lambda j:hh("time10-target/"+names[j]))[:64],"rhythmic64":clocks[:64]}
    orig=json.loads(args.scores.read_text()); frozen=json.loads((args.scores.parent/"strong-frozen.json").read_text())
    v1lock=json.loads((args.scores.parent/"frozen.json").read_text())
    d={"ids":group,"local":times,"accession":s,"study":study}
    ta,tb,th=time_pairs(d,fit,1)
    tw=time_pairs(d,fit,2)
    src,dst,dt=[np.r_[v,tw[i]] for i,v in enumerate((ta,tb,th))]
    clockdata=X[:,clocks]; center=clockdata[train].mean(0); sd=clockdata[train].std(0).clip(.015)
    features=np.nan_to_num((clockdata-center)/sd,nan=0.)
    qbank=[]
    for alpha in (.03,.3,3.,30.):
        val=ridge(features[timed],cart(cyclic(phase[timed])),group[timed],alpha)(features)
        q=val[:,0]+1j*val[:,1]; qbank.append(q/np.maximum(abs(q),1e-10))
    held={"V1":time_pairs(d,v1,2)}; a=[];b=[];h=[]; bad=0
    for uid in sorted(v3):
        rows=np.where(group==uid)[0]
        hour=lambda j: int(re.search(r"_X(\d+)hr$",s[j]).group(1))
        order=sorted(rows,key=hour)
        assert len(set(map(hour,order)))==len(order)
        for i,j,k in zip(order,order[1:],order[2:]):
            gaps=np.array([hour(j)-hour(i),hour(k)-hour(j)])
            measured=(times[[j,k]]-times[[i,j]])%24
            np.testing.assert_allclose(gaps,measured,atol=1e-12)
            if np.all(np.abs(gaps-2)<=.75):
                a.append(i); b.append(k); h.append(gaps.sum())
            else: bad+=1
    held["V3"]=np.array(a),np.array(b),np.array(h)
    errors={}; evidence={}
    def same(label,a,b):
        np.testing.assert_allclose(a,b,atol=3e-8,rtol=2e-9,equal_nan=True)
        v=float(np.nanmax(np.abs(np.asarray(a)-b)))
        errors[label]=max(v,errors.get(label,0.))
    ok=(study=="V3")&np.isfinite(phase)
    same("v3_label_melatonin",(phase[ok]-times[ok]+meta.DLMO25.to_numpy(float)[ok]+12)%24-12,0.)
    for cohort,(a,b,h) in held.items():
        g=group[a]; evidence[cohort]={}
        for view,cols in views.items():
            scores=orig[cohort][view]
            lock=frozen[view]
            y=X[:,cols]; base=np.mean([y[group==u].mean(0) for u in fit],axis=0)
            input_=np.where(np.isfinite(y),y,base)
            ref=ridge(cart(cyclic(phase[timed])),y[timed],group[timed],1e-7)
            wi=v1lock[view]["index"]["world"]//3; di,dj=divmod(v1lock[view]["index"]["direct"],3)
            q=qbank[wi];qd=qbank[di]
            feat=lambda ix,h:np.c_[input_[ix],cart(qd[ix]),cart(qd[ix]*cyclic(h)),h/6,input_[ix]*h[:,None]/6]
            std_direct=ridge(feat(src,dt),y[dst]-input_[src],group[src],(.03,.3,3.)[dj])
            def predict(start,q,h,setting):
                half,beta,mix=setting
                common=np.exp2(-h[:,None]/half) if half else np.zeros((len(h),1))
                origin=base+beta*(ref(cart(q))-base)
                end=base+beta*(ref(cart(q*cyclic(h)))-base)
                if mix:
                    residue=input_-(base+beta*(ref(cart(qbank[wi]))-base))
                    numerator=np.mean([(residue[ta][group[ta]==u]*residue[tb][group[ta]==u]).mean(0) for u in sorted(set(group[ta]))],0)
                    denominator=np.mean([(residue[ta][group[ta]==u]**2).mean(0) for u in sorted(set(group[ta]))],0)
                    retention=(numerator/np.maximum(denominator,1e-10)).clip(.01,.9999)
                    common=(1-mix)*common+mix*retention**(h[:,None]/3)
                return end+common*(input_[start]-origin)
            preds={name:predict(a,q[a],h,lock[key]) for name,key in (("world","world"),("strong_direct","direct_choice"),("shrunk_origin","no_phase_choice"))}
            preds["direct"]=input_[a]+std_direct(feat(a,h));preds["persistence"]=input_[a]
            file=args.run/(cohort+"_"+view+".npz")
            with np.load(file) as ar:
                for n,k in ((a,"source_row"),(b,"target_row"),(g,"group")): np.testing.assert_array_equal(n,ar[k])
                same("step_hours",h,ar["hours"]);same("raw_endpoint",y[b],ar["target"])
                per={k:individual(y[b],v,g) for k,v in preds.items()}
                for k,pred in preds.items():
                    same("forecast_"+k,pred,ar[k]);same("metrics",np.mean(list(per[k].values())),scores["macro"][k])
                wrong=[]
                for j,idx in enumerate(a):
                    peers=np.flatnonzero(g!=g[j])
                    exchange=predict(np.full(len(peers),idx),q[a[peers]],np.full(len(peers),h[j]),lock["world"])
                    wrong.append(np.sqrt(np.nanmean((exchange-y[b[j]])**2,axis=1)).mean())
                same("wrong_identity",ar["wrong"],wrong)
                wrongby={u:np.mean(np.array(wrong)[g==u]) for u in sorted(set(g))}
                same("wrong_macro",np.mean(list(wrongby.values())),scores["macro"]["wrong_phase"])
            paired={}
            for method in ("strong_direct","shrunk_origin","direct"):
                dif=np.array([per["world"][u]-per[method][u] for u in sorted(set(g))])
                draw=np.random.default_rng(662).choice(dif,(5000,len(dif)),replace=True).mean(1)
                ci=np.quantile(draw,[.025,.975]); out=scores["paired"][method]
                same("paired_effect",dif.mean(),out["delta"])
                same("subject_bootstrap",ci,out["ci95"]); assert int((dif < -1e-12).sum())==out["wins"]
                paired[method]={"delta":float(dif.mean()),"wins":out["wins"],"ci95":ci.tolist()}
            ok=np.isfinite(phase[a]); label=cyclic(phase[a[ok]])
            phase_err=np.abs(np.angle(q[a][ok]*np.conjugate(label)))*12/np.pi
            perclock=np.mean([phase_err[g[ok]==u].mean() for u in sorted(set(g[ok]))])
            same("phase_mae",perclock,scores["phase_mae"])
            oracle=predict(a[ok],label,h[ok],lock["world"])
            same("oracle",np.mean(list(individual(y[b[ok]],oracle,g[ok]).values())),scores["oracle"])
            same("oracle_common_support",np.mean(list(individual(y[b[ok]],preds["world"][ok],g[ok]).values())),scores["world_on_oracle_subset"])
            support=np.isfinite(y[b]).sum(1)
            assert scores["min_gene_support"]==min(support) and scores["n"]==len(a) and scores["phase_labels"]==sum(ok)
            assert scores["subjects"]==len(set(g))
            evidence[cohort][view]=dict(samples=int((study==cohort).sum()),source_subjects=len(set(group[study==cohort])),
                complete_queries=len(a),retained_subjects=len(set(g)),queries_by_subject={u:int(sum(g==u)) for u in sorted(set(g))},
                total_hours_range=[float(min(h)),float(max(h))],valid_phase_labels=int(ok.sum()),phase_label_subjects=len(set(g[ok])),
                missing_target_genes=[int(64-max(support)),int(64-min(support))],paired=paired)
    res=dict(source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),overlapping_published_subject_ids=0,
             v3_time_triples_excluded=bad,max_absolute_difference=errors,replay=evidence)
    args.out.write_text(json.dumps(res,indent=2,allow_nan=False))
    print(json.dumps({k:{v:[d["complete_queries"],d["paired"]["strong_direct"]] for v,d in info.items()} for k,info in evidence.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","run","scores","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
