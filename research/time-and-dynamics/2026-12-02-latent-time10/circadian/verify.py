"""V1 external blood replay, starting from the authors' RData and using dual ridge."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyreadr


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cyclic(t):
    return np.exp(1j*np.asarray(t)*np.pi/12.)


def cart(q):
    return np.stack((q.real,q.imag),axis=-1)


def time_pairs(d, subjects, hops):
    triples=[]
    for person in sorted(subjects):
        ix=np.where(d["ids"]==person)[0]
        assert len(set(d["study"][ix]))==1
        seq=ix[np.argsort([int(s.removeprefix("GSM")) for s in d["accession"][ix]],kind="stable")]
        nominal = {"TrTe":3., "V1":4.}[d["study"][seq[0]]]
        for span in zip(*(seq[j:len(seq)-hops+j] for j in range(hops+1))):
            gap = tuple((float(d["local"][b])-d["local"][a])%24 for a,b in zip(span[:-1],span[1:]))
            if all(nominal-.75 <= h <= nominal+.75 for h in gap):
                triples.append((span[0], span[-1], sum(gap)))
    return tuple(map(np.array,zip(*triples)))


def ridge(u,v,groups,alpha):
    n=len(groups)
    _,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    m=1./counts[inv];m/=m.sum()
    cx=np.sum(m[:,None]*u,0); cy=np.sum(m[:,None]*v,0)
    basis=(u-cx)*np.sqrt(m)[:,None]
    gram=basis@basis.T
    reg=alpha*max(np.trace(gram)/u.shape[1],1e-10)
    weight=np.linalg.solve(gram+reg*np.eye(n),np.sqrt(m)[:,None]*(v-cy))
    return lambda x: cy+((x-cx)@basis.T)@weight


def individual(obs,est,groups):
    sq=(obs-est)**2
    row=np.sqrt(np.nansum(sq,axis=1)/np.isfinite(sq).sum(axis=1))
    return {str(g):float(row[groups==g].mean()) for g in sorted(set(groups))}


def compare(own, baseline):
    assert own.keys()==baseline.keys()
    keys=sorted(own)
    v=np.array([own[g]-baseline[g] for g in keys])
    rng=np.random.default_rng(3219)
    b=v[rng.integers(0,len(keys),size=(10000,len(keys)))].mean(1)
    return dict(subjects=len(keys),mean_difference=float(v.mean()),world_lower=int((v<0).sum()),
                bootstrap95=np.quantile(b,[.025,.975]).tolist())


def check(args):
    delta={}
    def same(label,p,q,tol=2e-8):
        np.testing.assert_allclose(p,q,rtol=tol,atol=tol,equal_nan=True)
        err=float(np.nanmax(np.abs(np.asarray(p)-q)))
        delta[label]=max(delta.get(label,0.),err)
    src=pyreadr.read_r(str(args.source))
    original=src["all.meta"]
    expr=src["all.expr"]
    accession=original["samp"].astype(str).to_numpy()
    select=(original["study"].astype(str).isin(["TrTe","V1"]) & (original["cond"]==1)).to_numpy()
    meta=original.iloc[np.flatnonzero(select)]
    samples=accession[select]
    assert len(samples)==len(set(samples))
    ids=np.array([v.split(".",1)[0] for v in meta["ID"].astype(str)])
    labels=meta["study"].astype(str).to_numpy()
    stages=meta["CPhrs"].to_numpy(float)
    times=meta["LocalTime"].to_numpy(float)
    dlmo=meta["DLMO25"].to_numpy(float)
    angle=meta["CPdeg"].to_numpy(float)
    observed=np.isfinite(stages)
    assert np.array_equal(observed,np.isfinite(dlmo))
    same("melatonin_origin",(stages[observed]-times[observed]+dlmo[observed]+12)%24-12,0.)
    same("recorded_phase_angle",(stages[observed]-angle[observed]/15.+12)%24-12,0.)
    desc=dict(zip(("TrTe","V1"),("Sleep Extension","In phase with respect to melatonin")))
    for label,arm in desc.items(): assert meta.loc[labels==label,"ID"].astype(str).str.contains(arm,regex=False).all()
    genes=expr.index.to_numpy(str)
    with np.load(args.panel) as raw:
        assert str(raw["source_sha256"])==sha(args.source)
        for key,data in (("accession",samples),("ids",ids),("study",labels),("genes",genes)):
            np.testing.assert_array_equal(raw[key],data)
        same("raw_phase",raw["phase"],stages)
        same("sample_clock",raw["local"],times)
        x=raw["rna"].astype(float)
        # Percentile = (number below this value + half its tie count)/n.
        for i,s in enumerate(samples):
            v=expr[s].to_numpy(float)
            good=np.isfinite(v); vals=v[good]
            unique,inverse,n=np.unique(vals,return_inverse=True,return_counts=True)
            expected=(n.cumsum()-n*.5)/len(vals)
            assert np.array_equal(np.isfinite(x[i]),good)
            same("source_rank",x[i,good],expected[inverse].astype("f4"),1e-10)
    del expr,src
    ds={"accession":samples,"ids":ids,"study":labels,"local":times}
    sha_name=lambda s:hashlib.sha256(s.encode()).digest()
    trainonly=set(ids[labels=="TrTe"]); test=set(ids[labels=="V1"])
    assert trainonly.isdisjoint(test)
    order=sorted(trainonly,key=lambda g:sha_name("time10-circ/"+g))
    development=set(order[::5]);train=trainonly-development
    training=np.isin(ids,list(train)); good_clock=training & np.isfinite(stages)
    valid=np.flatnonzero(np.isfinite(x[training]).all(0))
    tr=x[good_clock][:,valid].copy()
    z=cart(cyclic(stages[good_clock]))
    for g in train:
        mask=ids[good_clock]==g
        if np.any(mask):
            z[mask]-=z[mask].mean(0); tr[mask]-=tr[mask].mean(0)
    # Orthogonal projection onto the two group-centered periodic coordinates.
    orth=np.linalg.qr(z,mode="reduced")[0]
    strength=((orth.T@tr)**2).sum(0)/np.maximum((tr*tr).sum(0),1e-12)
    clockcols=valid[np.argsort(-strength,kind="stable")[:128]]
    hashcols=sorted(valid,key=lambda i:sha_name("time10-target/"+genes[i]))[:64]
    source=x[:,clockcols]
    mu=source[training].mean(0)
    std=np.maximum(source[training].std(0),.015)
    standardized=np.nan_to_num((source-mu)/std,nan=0.)
    clocks=[]
    for penalty in (.03,.3,3.,30.):
        fitted=ridge(standardized[good_clock],cart(cyclic(stages[good_clock])),ids[good_clock],penalty)
        p=fitted(standardized)
        qc=p[:,0]+1j*p[:,1]
        clocks.append(qc/np.maximum(abs(qc),1e-10))
    dataset=[time_pairs(ds,train,s) for s in (1,2)]
    atr,btr,htr=[np.concatenate([j[i] for j in dataset]) for i in range(3)]
    ad,bd,hd=time_pairs(ds,development,2)
    a,b,h=time_pairs(ds,test,2)
    successor={}
    for uid in test:
        steps=sorted(np.where(ids==uid)[0],key=lambda i:int(samples[i][3:]))
        successor.update(zip(steps[:-1],steps[1:]))
    middle=np.array([successor[i] for i in a]); assert np.array_equal([successor[i] for i in middle],b)
    report=json.loads((args.run/"scores.json").read_text())
    selected=json.loads((args.run/"frozen.json").read_text())
    checks={}
    for name,cols in (("hash64",hashcols),("rhythmic64",clockcols[:64])):
        truth=x[:,cols]
        mean=np.mean(np.stack([truth[ids==uid].mean(0) for uid in sorted(train)]),axis=0)
        origin=np.where(np.isfinite(truth),truth,mean)
        ref=ridge(cart(cyclic(stages[good_clock])),truth[good_clock],ids[good_clock],1e-7)
        feats=lambda start,q,h: np.column_stack([origin[start],cart(q[start]),cart(q[start]*cyclic(h)),h/6.,origin[start]*h[:,None]/6.])
        def world(start,q,h,half):
            return ref(cart(q*cyclic(h)))+2**(-h[:,None]/half)*(origin[start]-ref(cart(q)))
        fits=[];world_scores=[];baseline_scores=[]
        for j,q in enumerate(clocks):
            for half,reg in zip((4.,12.,48.),(.03,.3,3.)):
                calc=ridge(feats(atr,q,htr),truth[btr]-origin[atr],ids[atr],reg)
                fits.append(calc)
                wp=world(ad,q[ad],hd,half)
                dp=origin[ad]+calc(feats(ad,q,hd))
                world_scores.append(np.mean(list(individual(truth[bd],wp,ids[ad]).values())))
                baseline_scores.append(np.mean(list(individual(truth[bd],dp,ids[ad]).values())))
        key=selected[name]
        same("dev_world",world_scores,key["grid"]["world"])
        same("dev_direct",baseline_scores,key["grid"]["direct"])
        wi=int(np.argmin(world_scores)); di=int(np.argmin(baseline_scores))
        assert key["index"]==dict(world=wi,direct=di)
        match=wi//3*3+np.argmin(baseline_scores[wi//3*3:wi//3*3+3])
        q=clocks[wi//3][a]; half=(4.,12.,48.)[wi%3]
        future=world(a,q,h,half)
        array={"world":future,"closed_form":future,
               "direct":origin[a]+fits[di](feats(a,clocks[di//3],h)),
               "matched_direct":origin[a]+fits[match](feats(a,clocks[wi//3],h)),
               "frozen_phase":ref(cart(q))+2**(-h[:,None]/half)*(origin[a]-ref(cart(q))),
               "phase_only":ref(cart(q*cyclic(h))),"common":np.broadcast_to(mean,future.shape),
               "persistence":origin[a]}
        per={}
        with np.load(args.run/(name+".npz")) as out:
            for field,val in (("src",a),("dst",b),("group",ids[a]),("clock_columns",clockcols),("columns",cols)):
                np.testing.assert_array_equal(out[field],val)
            same("duration_only",out["dt1"]+out["dt2"],h)
            same("first_interval",out["dt1"],(times[middle]-times[a])%24)
            same("second_interval",out["dt2"],(times[b]-times[middle])%24)
            same("physiologic_label",out["actual_phase"],stages[a])
            same("raw_endpoint",out["target"],truth[b])
            same("phase_direction",out["phase"],cart(q))
            for method,pred in array.items():
                same("held_prediction",out[method],pred)
                per[method]=individual(truth[b],pred,ids[a])
                for g,e in per[method].items():
                    same("subject_score",e,report[name]["by_subject"][method][g])
                same("panel_score",np.mean(list(per[method].values())),report[name]["scores"][method])
        observed=np.isfinite(stages[a])
        label=cyclic(stages[a][observed])
        geo=np.abs(np.angle(q[observed]*np.conjugate(label)))*12/np.pi
        phase_by_group={g:float(geo[ids[a][observed]==g].mean()) for g in set(ids[a][observed])}
        same("circular_mae",np.mean(list(phase_by_group.values())),report[name]["phase_mae_hours"])
        oracle=individual(truth[b[observed]],world(a[observed],label,h[observed],half),ids[a][observed])
        matched={key:individual(truth[b[observed]],v[observed],ids[a][observed]) for key,v in array.items()}
        same("oracle",np.mean(list(oracle.values())),report[name]["oracle_matched"])
        same("oracle_subset",np.mean(list(matched["world"].values())),report[name]["world_on_oracle_subset"])
        checks[name]=dict(n_query=len(a),n_subject=len(set(ids[a])),phase_label_queries=int(observed.sum()),
                          phase_label_subjects=len(oracle),phase_mae_hours=float(np.mean(list(phase_by_group.values()))),
                          min_genes_scored=int(np.isfinite(truth[b]).sum(1).min()),
                          world_minus={n:compare(per["world"],per[n]) for n in ("frozen_phase","direct","matched_direct","persistence","common","phase_only")},
                          oracle_minus={n:compare(oracle,matched[n]) for n in ("world","frozen_phase","direct")})
    return dict(max_absolute_difference=delta,fit_subjects=len(train),development_subjects=len(development),
                held_subjects=len(test),overlapping_published_subject_ids=sorted(trainonly & test),all_ranked_samples=len(x),
                study_subject_ids={k:sorted(set(ids[labels==k])) for k in desc},panels=checks)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ("source","panel","run","out"): ap.add_argument("--"+field,type=Path,required=True)
    a=ap.parse_args()
    res=check(a)
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False))
    print(json.dumps({k:{m:v["world_minus"][m] for m in ("direct","frozen_phase")} for k,v in res["panels"].items()}))
