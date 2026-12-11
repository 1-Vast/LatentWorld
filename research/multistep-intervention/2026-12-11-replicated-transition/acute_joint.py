"""External static RNA geometry and finite-budget adaptation to paired acute recovery."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

import acute_crossfit as ac


STEPS = 24
METHODS = ("static", "dynamic", "progressive", "fixed_warm", "fixed_cold", "joint_exact")


def shared_genes(src, dst):
    def keys(p):
        ids, syms = [], []
        for gene, symbol in zip(p["gene"].astype(str), p["gene_symbol"].astype(str)):
            match = re.fullmatch(r"(ENSG\d{11})(?:\.\d+)?",gene.strip())
            ids.append(match[1] if match else "")
            s = symbol.strip().upper()
            syms.append(s if s not in ("","NA","NAN","NONE","UNKNOWN","-",".") and re.fullmatch(r"[A-Z0-9_.-]+",s) else "")
        return ids,syms
    sid,ss = keys(src)
    tid,ts = keys(dst)
    sc,tc,ssn,tsn = map(Counter,(sid,tid,ss,ts))
    lookup = {v:i for i,v in enumerate(sid) if v and sc[v]==1}
    symbols = {v:i for i,v in enumerate(ss) if v and ssn[v]==1}
    paired = {j:(lookup[v],"ensembl") for j,v in enumerate(tid) if v in lookup and tc[v]==1}
    used = {i for i,_ in paired.values()}
    for j,s in enumerate(ts):
        if j in paired or not s or tsn[s]!=1 or s not in symbols:
            continue
        i=symbols[s]
        if i in used or (tid[j] and sid[i]) or (tid[j] and tc[tid[j]]!=1) or (sid[i] and sc[sid[i]]!=1):
            continue
        paired[j]=(i,"symbol")
        used.add(i)
    order=np.array(sorted(paired),int)
    return np.array([paired[j][0] for j in order],int),order,np.array([paired[j][1] for j in order])


def external(src, donors):
    # Equal donor mass split over that donor's snapshots. No visit, leg, or time labels.
    who,idx,counts=np.unique(donors,return_inverse=True,return_counts=True)
    mass=1./(len(who)*counts[idx])
    observed=np.isfinite(src)
    denominator=mass@observed
    mean=(mass@np.where(observed,src,0.))/np.maximum(denominator,1e-20)
    factor=np.where(observed,src-mean,0.)*np.sqrt(mass[:,None])
    return factor


def top(mat,r):
    return np.linalg.eigh(mat)[1][:,-r:][:,::-1]


def retraction(initial,sequence,s,t):
    # On the Grassmann manifold the projector gradient trajectory of tr(B' M B)
    # has subspace span(exp(2*time*M) B0); QR picks orthonormal coordinates.
    b=initial
    cache={}
    for mix in sequence:
        if mix not in cache:
            vals,vecs=np.linalg.eigh((1.-mix)*s+mix*t)
            cache[mix]=(vecs*np.exp(2.*vals))@vecs.T
        b=np.linalg.qr(cache[mix]@b,mode="reduced")[0]
    return b


def learn_spaces(source, blocks, velocities):
    n,k,g=blocks.shape
    matrix=np.concatenate((source,blocks.reshape(-1,g),velocities.reshape(-1,g)))
    q,r=np.linalg.qr(matrix.T,mode="reduced")
    rotation,singular,vt=np.linalg.svd(r,full_matrices=False)
    support=singular>max(singular[0],1e-30)*1e-10
    q=q@rotation[:,support]
    reduced=(singular[support,None]*vt[support]).T
    ns=len(source)
    static_factor=reduced[:ns]
    x,v=reduced[ns:].reshape(2,n,k,-1)
    c=(x.sum(0).T@v.sum(0)-np.einsum("uki,ukj->ij",x,v))/(n*(n-1)*k)
    s=static_factor.T@static_factor
    t=c@c.T+c.T@c
    if min(np.trace(s),np.trace(t))<=1e-20:
        raise ValueError("No estimable static/dynamic energy")
    s/=np.trace(s)
    t/=np.trace(t)
    rank=min(3, *(int((e>e[-1]*1e-10).sum()) for e in (np.linalg.eigvalsh(s),np.linalg.eigvalsh(t))))
    if rank<1:
        raise ValueError("Unsupported common rank")
    warm=top(s,rank)
    cold=np.linalg.qr(q.T@np.random.default_rng(117).normal(size=(g,rank)),mode="reduced")[0]
    half=[.5]*STEPS
    mid=retraction(warm,[.25]*(STEPS//2),s,t)
    coords=dict(static=warm,dynamic=top(t,rank),progressive=retraction(mid,[.5]*(STEPS//2),s,t),
                fixed_warm=retraction(warm,half,s,t),fixed_cold=retraction(cold,half,s,t),
                joint_exact=top((s+t)/2,rank))
    w=dict(q=q,static_matrix=s,dynamic_matrix=t,cold_initial=cold,progressive_mid=mid)
    objective={}
    for method,b in coords.items():
        w[method+"_basis"]=q@b
        static_score=float(np.sum(b*(s@b)))
        dynamic_score=float(np.sum(b*(t@b)))
        optimum=coords["joint_exact"]
        objective[method]=dict(static=static_score,dynamic=dynamic_score,joint=(static_score+dynamic_score)/2,
                               cos_to_joint_optimum=np.linalg.svd(optimum.T@b,compute_uv=False).tolist())
    return w,objective


def flow(y,start,obs,w,method):
    b,center,m=w[method+"_basis"],w["center"],w["marker"]
    initial=y[:,:,:,0].mean(2)
    z0=(initial-center)@b
    z1,z4=((y[:,:,:,i]-center)@b for i in (1,2))
    recovery=ac.affine(z1,z4,3.)
    stop=ac.advance(z1,recovery,-1.)
    control=np.stack([ac.affine(z0,stop[:,:,a],1.) for a in (0,1)])
    reader=b[m]
    gram=reader.T@reader
    gain=np.linalg.solve(gram+max(np.trace(gram)/len(gram),1e-12)*np.eye(len(gram)),reader.T).T
    for key, val in (("early",control),("recovery",recovery),("gain",gain)):
        w[method+"_"+key]=val
    held=(start-center)@b
    cut=np.stack([ac.advance(ac.advance(held,entry,1.),recovery,1.) for entry in control],axis=2)
    expected=center[m]+cut@reader.T
    corrected=cut+np.where(np.isfinite(obs),obs-expected,0.)@gain
    preds={}
    for tag,state in (("open",cut),("obs15",corrected)):
        name=method+"_"+tag
        full=np.stack((state,ac.advance(state,recovery,3.)),axis=3)
        w["z_"+name]=full
        preds[name]=center+full@b.T
    return preds


def direct(y,start,obs,w):
    anchors=y[:,:,:,0].mean(2)
    m=w["marker"]
    origin=np.broadcast_to(start[:,:,None,:],(len(start),2,2,start.shape[-1]))
    out=dict(zero_change=np.repeat(origin[:,:,:,None],2,axis=3))
    for budget in (0,15):
        dest=np.empty_like(out["zero_change"])
        for a in (0,1):
            f0=anchors.reshape(-1,anchors.shape[-1])
            f1=np.take(y[:,:,a,1],m,axis=-1).reshape(-1,15)
            target=y[:,:,a,1:].reshape(len(f0),2,-1)
            x,means,scales,dual,bias=ac.ridge([f0,f1] if budget else [f0],target)
            test=[(start-means[0])/scales[0]]
            if budget:
                seen=obs[:,:,a]
                test.append(np.where(np.isfinite(seen),(seen-means[1])/scales[1],0.))
            val=np.concatenate(test,axis=-1)@x.T@dual
            dest[:,:,a]=bias+val.reshape(len(start),2,2,-1)
            prefix=f"direct{budget}_a{a}_"
            for key,value in (("x",x),("scales",scales),("dual",dual),("bias",bias)):
                w[prefix+key]=value
            for j,value in enumerate(means):
                w[prefix+f"mean{j}"]=value
        out["direct"+str(budget)]=dest
    return out


def load_files(panel,static):
    with np.load(panel,allow_pickle=False) as dst,np.load(static,allow_pickle=False) as src:
        if set(src["gsm"].astype(str))&set(dst["gsm"].astype(str)):
            raise ValueError("The external snapshots overlap the dynamic libraries")
        si,ti,route=shared_genes(src,dst)
        names,idx,platform=ac.records(dst)
        return (names,idx,platform,dst["expression"][:,ti],src["expression"][:,si],src["unit"].astype(str),
                dst["gene"].astype(str)[ti],dst["gene_symbol"].astype(str)[ti],si,ti,route)


def estimate(panel,static,out):
    names,idx,platform,y,src,donor,gene,sym,si,ti,route=load_files(panel,static)
    out.mkdir(parents=True,exist_ok=True)
    source_ok=np.isfinite(src).mean(0)>=.8
    rows,folds=[],[]
    for scheme,number,train,held in ac.splits(names,platform):
        if scheme=="hold2":
            continue
        raw=np.asarray(y[idx[train]],float)
        use=np.flatnonzero(source_ok&np.isfinite(raw).all((0,1,2,3))&(raw[:,0,:,0].mean((0,1))>np.log(2)))
        if len(use)<19:
            raise ValueError("Insufficient shared eligible Ensembl/symbol axis")
        alive=raw[...,use]
        x,v=ac.changes(alive)
        w,obj=learn_spaces(external(src[:,use],donor),x,v)
        avg=alive[:,:,:,0].mean(2)
        center=(avg.mean((0,1))+alive[:,:,:,1].mean((0,1,2))+alive[:,:,:,2].mean((0,1,2)))/3
        marker=np.argsort(-alive[:,:,:,1].reshape(-1,len(use)).var(0),kind="stable")[:15]
        score=np.setdiff1d(np.arange(len(use)),marker)
        n=len(held)
        legs=y[np.ix_(idx[held,:,:,0].ravel(),use)].reshape(n,2,2,-1)
        start=np.where(np.isfinite(legs),legs,avg.mean((0,1))).mean(2)
        obs=y[np.ix_(idx[held,:,:,1].ravel(),use[marker])].reshape(n,2,2,15)
        w.update(gene=gene[use],symbol=sym[use],static_index=si[use],target_index=ti[use],id_route=route[use],
                 marker=marker,score=score,center=center,train=idx[train],test=idx[held],train_unit=names[train],
                 test_unit=names[held],train_platform=platform[train],test_platform=platform[held],early=start,measured=obs)
        predictions=direct(alive,start,obs,w)
        for method in METHODS:
            predictions.update(flow(alive,start,obs,w,method))
        truth=y[idx[held,:,:,1:]][...,use]
        valid=np.isfinite(truth[...,score]).all((1,2,3))
        if not valid.any(1).all():
            raise ValueError("No observed score support")
        for method,pred in predictions.items():
            w["pred_"+method]=pred.astype(np.float32)
            for j,u in enumerate(names[held]):
                s=score[valid[j]]
                loss=ac.risks(truth[j][...,s],pred[j][...,s])
                rows.extend((scheme,number,u,platform[held[j]],method,k,val) for k,val in loss.items())
        folder=out/scheme
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/f"fold_{number}.npz",**w,truth=truth,valid_score=valid)
        folds.append(dict(scheme=scheme,fold=number,test=names[held].tolist(),train=names[train].tolist(),
                          genes=len(use),by_id=dict(Counter(route[use].tolist())),objectives=obj))
    with (out/"scores.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("scheme","fold","unit","platform","method","metric","mse"))
        writer.writerows(rows)
    macro,by_platform={},{}
    for scheme,_,_,p,method,k,mse in rows:
        macro.setdefault(scheme,{}).setdefault(method,{}).setdefault(k,[]).append(mse)
        if scheme=="platform":
            by_platform.setdefault(p,{}).setdefault(method,{}).setdefault(k,[]).append(mse)
    for report in (macro,by_platform):
        for methods in report.values():
            for scores in methods.values():
                for k,values in scores.items():
                    scores[k]=float(np.sqrt(np.mean(values)))
    summary=dict(macro_rmse=macro,platform_specific_rmse=by_platform,folds=folds,source_snapshots=len(src),
                 source_donors=len(np.unique(donor)),identifier_overlap=len(gene),source_80pct_covered=int(source_ok.sum()),
                 static_support="Source-complete >=80% of snapshots; missing source entries mean-imputed after "
                                "equal donor weighting. Both sources use log1p FPKM. No pooled domain normalization.",
                 objective="Common three-or-fewer orthonormal directions maximize trace of the projected mixture "
                           "of trace-normalized source covariance and destination cross-donor dynamic energy. "
                           "Progressive/warm/cold optimize 24 Grassmann steps of size 1. Progressive uses dynamic "
                           "weight .25 for 12 steps and .5 for 12; fixed uses .5 for all 24. Exact_joint gives "
                           "the final global objective optimum. The frozen geometry is estimated on the external "
                           "snapshots restricted to each fold's shared eligible gene set. Finite-budget differences do not establish a "
                           "distinct converged solution. Frozen means frozen subspace; target transition and "
                           "readout center remain calibrated on the training donors for all arms.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


def verify(panel,static,out):
    names,idx,platform,y,src,donor,_,_,si,ti,_=load_files(panel,static)
    with (out/"scores.csv").open(newline="") as f:
        ledger={(r["scheme"],int(r["fold"]),r["unit"],r["method"],r["metric"]):float(r["mse"])
                for r in csv.DictReader(f)}
    checks=0
    for scheme,number,tr,held in ac.splits(names,platform):
        if scheme=="hold2":
            continue
        with np.load(out/scheme/f"fold_{number}.npz",allow_pickle=False) as ar:
            np.testing.assert_array_equal(ar["train"],idx[tr])
            np.testing.assert_array_equal(ar["test"],idx[held])
            raw=y[idx[tr]]
            use=np.flatnonzero((np.isfinite(src).mean(0)>=.8)&np.isfinite(raw).all((0,1,2,3))
                               &(raw[:,0,:,0].mean((0,1))>np.log(2)))
            np.testing.assert_array_equal(si[use],ar["static_index"])
            np.testing.assert_array_equal(ti[use],ar["target_index"])
            reduced=ar["q"]
            np.testing.assert_allclose(reduced.T@reduced,np.eye(reduced.shape[1]),atol=1e-9)
            sf=external(src[:,use],donor)@reduced
            s=sf.T@sf
            s/=np.trace(s)
            x,v=ac.changes(raw[...,use])
            xd,vd=x@reduced,v@reduced
            n,k=xd.shape[:2]
            c=sum(xd[i].T@vd[j] for i in range(n) for j in range(n) if i!=j)/(n*(n-1)*k)
            t=c@c.T+c.T@c
            t/=np.trace(t)
            np.testing.assert_allclose(s,ar["static_matrix"],atol=1e-9)
            np.testing.assert_allclose(t,ar["dynamic_matrix"],atol=1e-9)
            rank=ar["static_basis"].shape[1]
            warm=reduced.T@ar["static_basis"]
            final=(s+t)/2
            # Evaluate four-step blocks of the exact subspace flow; this avoids
            # loss of weaker directions when a single long exponential is ill conditioned.
            def long_step(q,mat,steps):
                vals,vecs=np.linalg.eigh(mat)
                for start in range(0,steps,4):
                    length=min(4,steps-start)
                    q=np.linalg.qr(vecs@(np.exp(2*length*(vals-vals[-1]))[:,None]*(vecs.T@q)),mode="reduced")[0]
                return q
            mid=long_step(warm,.75*s+.25*t,STEPS//2)
            replay={"progressive":long_step(mid,final,STEPS//2),"fixed_warm":long_step(warm,final,STEPS),
                    "fixed_cold":long_step(ar["cold_initial"],final,STEPS)}
            target=y[idx[held]][...,use]
            truth=target[:,:,:,1:]
            np.testing.assert_allclose(ar["truth"],truth)
            m=ar["marker"]
            train_y=raw[...,use]
            np.testing.assert_array_equal(m,np.argsort(-train_y[:,:,:,1].reshape(-1,len(use)).var(0),kind="stable")[:15])
            np.testing.assert_array_equal(ar["score"],np.setdiff1d(np.arange(len(use)),m))
            origin=np.where(np.isfinite(target[:,:,:,0]),target[:,:,:,0],train_y[:,:,:,0].mean((0,1,2))).mean(2)
            np.testing.assert_allclose(ar["early"],origin)
            observed=target[:,:,:,1][...,m]
            np.testing.assert_allclose(ar["measured"],observed)
            valids=np.isfinite(truth[...,ar["score"]]).all((1,2,3))
            np.testing.assert_array_equal(valids,ar["valid_score"])
            for method in METHODS:
                b=ar[method+"_basis"]
                z=reduced.T@b
                np.testing.assert_allclose(z.T@z,np.eye(rank),atol=1e-9)
                if method in replay:
                    np.testing.assert_allclose(np.linalg.svd(z.T@replay[method],compute_uv=False),np.ones(rank),atol=3e-5)
                else:
                    mat={"static":s,"dynamic":t,"joint_exact":final}[method]
                    np.testing.assert_allclose(np.sum(z*(mat@z)),np.sum(np.linalg.eigvalsh(mat)[-rank:]),
                                               atol=1e-9)
                init=(ar["early"]-ar["center"])@b
                early=ar[method+"_early"]
                rec=ar[method+"_recovery"]
                cut=np.stack([ac.advance(ac.advance(init,first,1.),rec,1.) for first in early],axis=2)
                predicted=ar["center"][m]+cut@b[m].T
                updated=cut+np.where(np.isfinite(observed),observed-predicted,0.)@ar[method+"_gain"]
                for tag,state in (("open",cut),("obs15",updated)):
                    late=ac.advance(ac.advance(state,rec,1.),rec,2.)
                    both=np.stack((state,late),axis=3)
                    np.testing.assert_allclose(ar["z_"+method+"_"+tag],both,atol=1e-8,rtol=1e-7)
                    np.testing.assert_allclose(ar["pred_"+method+"_"+tag],ar["center"]+both@b.T,atol=1e-6,rtol=1e-6)
            for key in (key for key in ar.files if key.startswith("pred_")):
                forecasts=ar[key].astype(float)
                for j,person in enumerate(names[held]):
                    cols=ar["score"][valids[j]]
                    for metric,val in ac.risks(truth[j][...,cols],forecasts[j][...,cols]).items():
                        np.testing.assert_allclose(ledger[scheme,number,person,key[5:],metric],val,atol=3e-7,rtol=3e-5)
                        checks+=1
    if checks!=len(ledger):
        raise ValueError("Incomplete prediction risk coverage")
    receipt=dict(replayed_mse=checks,check="Matched source/target columns, independent donor-pair moment, source "
                 "covariance, exact optima and finite-time Grassmann flows, observed marker and output support, "
                 "common recovery propagation and per-donor risks.")
    (out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("panel","static","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    (verify if a.verify_only else estimate)(a.panel,a.static,a.out)
