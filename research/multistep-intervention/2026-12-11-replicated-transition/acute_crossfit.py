"""Cross-donor predictive RNA axes for the unilateral exercise experiment GSE120862."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation


CODE = np.array([[1,-1,-1,1], [1,-1,1,-1], [1,1,-1,-1], [1,1,1,1]], float)
MODES = ("within", "cross")


def records(p):
    unit = p["unit"].astype(str)
    names = np.unique(unit)
    idx = np.empty((len(names),2,2,3), int)
    for i,h,a,t in np.ndindex(idx.shape):
        row = np.flatnonzero((unit == names[i]) & (p["history"] == h) & (p["action"] == a) & (p["stage"] == t))
        if len(row) != 1:
            raise ValueError(f"Missing or repeated registered biopsy {names[i]},{h},{a},{t}")
        idx[i,h,a,t] = row.item()
    platform = p["platform"].astype(str)[idx]
    if (len(unit) != idx.size or len(names) != 7 or not (platform == platform[:,0,0,0,None,None,None]).all()
            or len(np.unique(platform)) != 2):
        raise ValueError("Seven complete donors nested in two sequencing platforms are required")
    return names, idx, platform[:,0,0,0]


def splits(names, platforms):
    everyone = np.arange(len(names))
    for n in (1,2):
        for i,te in enumerate(combinations(everyone,n)):
            yield f"hold{n}", i, np.setdiff1d(everyone,te), list(te)
    for i,p in enumerate(np.unique(platforms)):
        yield "platform", i, everyone[platforms!=p], everyone[platforms==p].tolist()


def contrasts(block):
    return (CODE.T @ block.reshape(len(block),4,-1)) / 4


def changes(y):
    start = y[:,:,:,0].mean(2)
    return contrasts(y[:,:,:,1] - start[:,:,None]), contrasts(y[:,:,:,2] - y[:,:,:,1])


def spaces(x,v):
    n, k, g = x.shape
    q,r = np.linalg.qr(np.vstack((x.reshape(-1,g),v.reshape(-1,g))).T, mode="reduced")
    tiny = r.T.reshape(2,n,k,-1)
    xx,vv = tiny
    self_sum = np.einsum("uki,ukj->ij",xx,vv)
    all_sum = xx.sum(0).T @ vv.sum(0)
    moments = (self_sum / (n*k), (all_sum-self_sum) / (n*(n-1)*k))
    axes, spectra = {}, {}
    for mode,c in zip(MODES,moments):
        values,vectors = np.linalg.eigh(c @ c.T + c.T @ c)
        spectra[mode] = np.maximum(values[::-1],0.)
        axes[mode] = q @ vectors[:,-3:][:,::-1]
    # No arbitrary null-space coordinates. Both models have identical numerical rank.
    rank = min(3, *(np.sum(s > max(float(s[0]),1e-30)*1e-10) for s in spectra.values()))
    if rank < 1:
        raise ValueError("No supported predictive axis in this fold")
    return {m:b[:,:rank] for m,b in axes.items()},spectra


def affine(x,y,hours):
    """Common continuous affine rotation and contraction, fitted to paired state observations."""
    r = x.shape[-1]
    x,y = x.reshape(-1,r),y.reshape(-1,r)
    mx,my = x.mean(0),y.mean(0)
    xc,yc = x-mx,y-my
    u,_,vt = np.linalg.svd(yc.T @ xc)
    u[:,-1] *= np.linalg.det(u @ vt)
    rot = u @ vt
    norm = np.sum(xc*xc)
    rho = np.clip(np.sum((xc @ rot.T)*yc)/norm,.02,1.) if norm > 1e-16 else 1.
    skew = np.zeros((r,r))
    if r == 3:
        a,b,c = Rotation.from_matrix(rot).as_rotvec()
        skew = np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])
    if r == 2:
        angle = np.arctan2(rot[1,0],rot[0,0])
        skew[0,1],skew[1,0] = -angle,angle
    linear = skew + np.log(rho)*np.eye(r)
    aux = np.zeros((2*r,2*r))
    aux[:r,:r],aux[:r,r:] = linear,np.eye(r)
    b = np.linalg.solve(expm(aux)[:r,r:],my-expm(linear) @ mx)
    gen = np.zeros((r+1,r+1))
    gen[:r,:r],gen[:r,r] = linear,b
    return gen/hours


def advance(z,gen,hours):
    mat = expm(hours*gen)
    return z @ mat[:-1,:-1].T + mat[:-1,-1]


def fit(raw):
    good = np.isfinite(raw).all((0,1,2,3)) & (raw[:,0,:,0].mean((0,1)) > np.log(2.))
    genes = np.flatnonzero(good)
    if len(genes) < 19:
        raise ValueError("Insufficient training gene support")
    y = np.take(raw,genes,axis=-1)
    start = y[:,:,:,0].mean(2)
    x,v = changes(y)
    axes,spectra = spaces(x,v)
    center = (start.mean((0,1))+y[:,:,:,1].mean((0,1,2))+y[:,:,:,2].mean((0,1,2)))/3
    variance = y[:,:,:,1].reshape(-1,len(genes)).var(0)
    marker = np.argsort(-variance,kind="stable")[:15]
    w = dict(genes=genes, marker=marker, score=np.setdiff1d(np.arange(len(genes)),marker),
             center=center, mean=y.mean(0), elapsed_hours=np.array([1.,1.,3.]))
    for mode,b in axes.items():
        z0 = (start-center) @ b
        z1,z4 = ((y[:,:,:,t]-center) @ b for t in (1,2))
        rec = affine(z1,z4,3.)
        stop = advance(z1,rec,-1.)
        # One early forcing field per action. Training history is never a lookup index.
        first = np.stack([affine(z0,stop[:,:,a],1.) for a in (0,1)])
        m = b[marker]
        gram = m.T @ m
        gain = np.linalg.solve(gram+max(np.trace(gram)/len(gram),1e-12)*np.eye(len(gram)),m.T).T
        w.update({mode+"_basis":b,mode+"_spectrum":spectra[mode],mode+"_early":first,
                  mode+"_recovery":rec,mode+"_gain":gain})
    # Shrink each role/interval using only cross-donor energy. Keep the full observed start anchor.
    averages,scales = [],[]
    for blocks in (x,v):
        avg = blocks.mean(0)
        within = np.sum(avg**2,axis=1)
        noise = blocks.var(0,ddof=1).sum(1)/len(blocks)
        factor = np.clip(1.-noise/np.maximum(within,1e-20),0.,1.)
        averages.append((CODE @ (factor[:,None]*avg)).reshape(2,2,-1))
        scales.append(factor)
    w["shrunk_changes"],w["shrink_factors"] = np.stack(averages),np.stack(scales)
    return w,y


def ridge(blocks,target):
    x,means,scales = [],[],[]
    for feature in blocks:
        center = feature.mean(0)
        residual = feature-center
        scale = max(float(np.sqrt(np.sum(residual**2)/len(residual))),1e-8)
        x.append(residual/scale)
        means.append(center)
        scales.append(scale)
    design = np.concatenate(x,axis=1)
    anchor = target.mean(0)
    dual = np.linalg.solve(design@design.T+np.eye(len(design)), (target-anchor).reshape(len(target),-1))
    return design,means,scales,dual,anchor


def predict(train,early,obs,w,swaps):
    n = len(early)
    outputs, params = {},{}
    for mode in MODES:
        b,control,rec,gain = (w[mode+"_"+k] for k in ("basis","early","recovery","gain"))
        z0 = (early-w["center"])@b
        params[mode+"_z0"] = z0
        z1 = np.stack([advance(advance(z0,control[a],1.),rec,1.) for a in (0,1)],axis=2)
        states = {"open":z1}
        if swaps:
            states["swap_delta"] = z0[:,:,None]+(z1-z0[:,:,None])[::-1]
        expect = w["center"][w["marker"]] + z1@b[w["marker"]].T
        for swap in ([False,True] if swaps else [False]):
            values = obs[::-1] if swap else obs
            innov = np.where(np.isfinite(values),values-expect,0.)
            states["swap_obs15" if swap else "obs15"] = z1+innov@gain
        for tag,cut in states.items():
            method = mode+"_"+tag
            end = advance(cut,rec,3.)
            params["z_"+method] = np.stack((cut,end),axis=3)
            outputs[method] = w["center"] + params["z_"+method]@b.T
    start = np.broadcast_to(early[:,:,None,:],(n,2,2,early.shape[-1]))
    outputs["zero_change"] = np.repeat(start[:,:,:,None],2,axis=3)
    outputs["template"] = np.broadcast_to(w["mean"][:,:,1:],outputs["zero_change"].shape)
    changes1,changes2 = w["shrunk_changes"]
    outputs["shrink_change"] = np.stack((start+changes1,start+changes1+changes2),axis=3)
    source = train[:,:,:,0].mean(2)
    m = w["marker"]
    for labeled in (False,True):
        for budget in (0,15):
            method = ("history_direct" if labeled else "direct")+str(budget)
            batches = {"own":np.empty_like(outputs["zero_change"])}
            if swaps and budget:
                batches["swap"] = np.empty_like(batches["own"])
            for a in (0,1):
                for hs in ([slice(0,1),slice(1,2)] if labeled else [slice(None)]):
                    tr_source = source[:,hs].reshape(-1,source.shape[-1])
                    tr_cut = np.take(train[:,hs,a,1],m,axis=-1).reshape(-1,len(m))
                    yt = train[:,hs,a,1:].reshape(len(tr_source),2,-1)
                    x,means,scales,dual,anchor = ridge([tr_source,tr_cut] if budget else [tr_source],yt)
                    group = method+f"_a{a}_h"+(str(hs.start) if labeled else "pooled")
                    params[group+"_x"],params[group+"_dual"],params[group+"_anchor"] = x,dual,anchor
                    params[group+"_scales"] = scales
                    for j,mean in enumerate(means):
                        params[group+f"_mean{j}"] = mean
                    for who,values in batches.items():
                        test = [(early[:,hs]-means[0])/scales[0]]
                        if budget:
                            measured = (obs[::-1] if who=="swap" else obs)[:,hs,a]
                            test.append(np.where(np.isfinite(measured),(measured-means[1])/scales[1],0.))
                        effect = np.concatenate(test,axis=-1) @ x.T @ dual
                        values[:,hs,a] = anchor + effect.reshape(n,early[:,hs].shape[1],2,-1)
            outputs[method] = batches["own"]
            if "swap" in batches:
                outputs[method+"_swap"] = batches["swap"]
    return outputs,params


def risks(truth,pred):
    residual = pred-truth
    cut,end = residual[:,:,0],residual[:,:,1]
    ca,ea = cut[:,1]-cut[:,0],end[:,1]-end[:,0]
    q1,q4 = ca[1]-ca[0],ea[1]-ea[0]
    values = dict(cut=cut,endpoint=end,cut_to4=end-cut,acute_at4=ea,interaction_at1=q1,
                  interaction_at4=q4,interaction_cut_to4=q4-q1)
    return {metric:float(np.mean(v*v)) for metric,v in values.items()}


def estimate(panel,out):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(panel,allow_pickle=False) as p:
        names,idx,platforms = records(p)
        all_rna,gene = p["expression"],p["gene"].astype(str)
    if all_rna.shape!=(idx.size,len(gene)) or len(set(gene))!=len(gene):
        raise ValueError("Invalid RNA or gene axis")
    ledger,folds = [],[]
    for scheme,number,tr,te in splits(names,platforms):
        w,train = fit(np.asarray(all_rna[idx[tr]],float))
        gg,m,score = w["genes"],w["marker"],w["score"]
        n = len(te)
        legs = np.asarray(all_rna[np.ix_(idx[te,:,:,0].ravel(),gg)],float).reshape(n,2,2,-1)
        # All histories, legs and training donors share the same imputation reference.
        early = np.where(np.isfinite(legs),legs,train[:,:,:,0].mean((0,1,2))).mean(2)
        obs = np.asarray(all_rna[np.ix_(idx[te,:,:,1].ravel(),gg[m])],float).reshape(n,2,2,15)
        output,params = predict(train,early,obs,w,scheme=="hold2")
        # Query the scoring genes/time points only after the cut and downstream predictions are fixed.
        truth = np.asarray(all_rna[idx[te,:,:,1:]][...,gg],float)
        valid = np.isfinite(truth[...,score]).all((1,2,3))
        if not valid.any(1).all():
            raise ValueError("No common measured outcomes for a held donor")
        stored = dict(**w,**params,train_rows=idx[tr],test_rows=idx[te],train_unit=names[tr],test_unit=names[te],
                      gene=gene[gg],early=early,measured_cut=obs,truth=truth,valid_score=valid,
                      test_platform=platforms[te],train_platform=platforms[tr])
        for method,forecasts in output.items():
            stored["pred_"+method] = forecasts.astype(np.float32)
            for j,person in enumerate(names[te]):
                s = score[valid[j]]
                loss = risks(truth[j][...,s],forecasts[j][...,s])
                ledger.extend((scheme,number,person,platforms[te[j]],method,k,v) for k,v in loss.items())
        folder = out/scheme
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/f"fold_{number}.npz",**stored)
        folds.append(dict(scheme=scheme,number=number,train=names[tr].tolist(),test=names[te].tolist(),
                          platform=platforms[te].tolist(),rank=w["cross_basis"].shape[1],
                          genes=len(gg),scored_genes=valid.sum(1).tolist(),markers=gene[gg[m]].tolist()))
    with (out/"scores.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("scheme","fold","unit","platform","method","metric","mse"))
        writer.writerows(ledger)
    per = {}
    site = {}
    for scheme,_,person,where,method,k,v in ledger:
        per.setdefault((scheme,method,k),{}).setdefault(person,[]).append(v)
        if scheme=="platform":
            site.setdefault((where,method,k),[]).append(v)
    macro,swaps,site_macro = {},{},{}
    for (scheme,method,k),people in per.items():
        macro.setdefault(scheme,{}).setdefault(method,{})[k] = float(
            np.sqrt(np.mean([np.mean(v) for v in people.values()])))
        if scheme=="hold2" and "swap" in method:
            own = method.replace("_swap_delta","_open").replace("_swap_obs15","_obs15").removesuffix("_swap")
            differences = {u:float(np.mean(np.asarray(v)-per[scheme,own,k][u])) for u,v in people.items()}
            swaps.setdefault(own,{})[k]=dict(mean=float(np.mean(list(differences.values()))),by_donor=differences)
    for (where,method,k),values in site.items():
        site_macro.setdefault(where,{}).setdefault(method,{})[k]=float(np.sqrt(np.mean(values)))
    report=dict(macro_rmse=macro,platform_specific_rmse=site_macro,swap_minus_own_mse=swaps,folds=folds,
                scheme="All 7 donors singly, all 21 distinct donor pairs, then each of 2 sequencing platforms. "
                       "For repeated pair holdouts, mean risk per donor then equal donor weighting. "
                       "The rest leg shares systemic exposure; training period and time order are inseparable. "
                       "Donor and sequencing platform are nested. A platform holdout is not a new cohort.",
                model="Two action-specific acute fields with history-blind intercepts; a single common recovery "
                      "field advances one hour to the cut and three more hours to the late measurement. The "
                      "held donor's bilateral baseline RNA supplies history information to both branches. Three or fewer shared "
                      "predictive axes; cross-donor calibration targets reproducible condition changes. "
                      "A fixed schedule can also be expressed as a direct affine map. No randomized second suffix.",
                baselines="direct uses raw baseline RNA with action-specific coefficients pooled across histories; "
                          "history_direct and template also know the training-period label. shrink_change keeps the "
                          "full observed baseline outside the low-dimensional state. Fixed ridge penalty 1 per block-normalized design.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


def verify_space(x,v,archive):
    """Reconstruct the signed moment by explicit donor pairs in a small joint span."""
    n,k,g = x.shape
    span = np.linalg.qr(np.concatenate((x.reshape(-1,g),v.reshape(-1,g))).T,mode="reduced")[0]
    xx,vv = x@span,v@span
    ranks=[]
    for mode in MODES:
        pairs=[(i,j) for i in range(n) for j in range(n) if (i==j)==(mode=="within")]
        c=sum(xx[i].T@vv[j] for i,j in pairs)/(k*len(pairs))
        gram = c@c.T+c.T@c
        eig = np.maximum(np.linalg.eigvalsh(gram)[::-1],0.)
        np.testing.assert_allclose(archive[mode+"_spectrum"],eig,atol=max(1e-12,eig[0]*1e-10),rtol=1e-7)
        ranks.append(int((eig>max(eig[0],1e-30)*1e-10).sum()))
        b=archive[mode+"_basis"]
        np.testing.assert_allclose(b.T@b,np.eye(b.shape[1]),atol=1e-8)
        np.testing.assert_allclose(span@(span.T@b),b,atol=1e-8)
        reduced=span.T@b
        np.testing.assert_allclose(gram@reduced,reduced*eig[:b.shape[1]],atol=max(1e-11,eig[0]*1e-9),rtol=1e-6)
    if min(3,*ranks)!=archive["cross_basis"].shape[1] or archive["cross_basis"].shape!=archive["within_basis"].shape:
        raise ValueError("Effective rank mismatch")


def verify(panel,out):
    with np.load(panel,allow_pickle=False) as p:
        names,idx,platforms=records(p)
        y=p["expression"]
    with (out/"scores.csv").open(newline="") as f:
        ledger={(r["scheme"],int(r["fold"]),r["unit"],r["method"],r["metric"]):float(r["mse"])
                for r in csv.DictReader(f)}
    checked,paths,nfold=0,0,0
    for scheme,number,tr,te in splits(names,platforms):
        with np.load(out/scheme/f"fold_{number}.npz",allow_pickle=False) as ar:
            np.testing.assert_array_equal(idx[tr],ar["train_rows"])
            np.testing.assert_array_equal(idx[te],ar["test_rows"])
            if scheme=="platform" and set(platforms[tr])&set(platforms[te]):
                raise ValueError("Platform leakage")
            source=np.asarray(y[idx[tr]],float)
            gg=np.flatnonzero(np.isfinite(source).all((0,1,2,3))&(source[:,0,:,0].mean((0,1))>np.log(2.)))
            np.testing.assert_array_equal(gg,ar["genes"])
            train=source[...,gg]
            m=np.argsort(-train[:,:,:,1].reshape(-1,len(gg)).var(0),kind="stable")[:15]
            np.testing.assert_array_equal(ar["marker"],m)
            # Explicit Hadamard sum avoids importing the basis fitter or its contrast routine.
            base=train[:,:,:,0].mean(2)[:,:,None,:]
            def had(block):
                arms=block.reshape(len(tr),4,-1)
                return np.stack([sum(CODE[i,k]*arms[:,i] for i in range(4))/4 for k in range(4)],axis=1)
            verify_space(had(train[:,:,:,1]-base),had(train[:,:,:,2]-train[:,:,:,1]),ar)
            test=np.asarray(y[idx[te]][...,gg],float)
            early=np.where(np.isfinite(test[:,:,:,0]),test[:,:,:,0],train[:,:,:,0].mean((0,1,2))).mean(2)
            obs=test[:,:,:,1][...,m]
            np.testing.assert_allclose(ar["early"],early)
            np.testing.assert_allclose(ar["measured_cut"],obs)
            truth=test[:,:,:,1:]
            np.testing.assert_allclose(ar["truth"],truth)
            score=np.setdiff1d(np.arange(len(gg)),m)
            valid=np.isfinite(truth[...,score]).all((1,2,3))
            np.testing.assert_array_equal(score,ar["score"])
            np.testing.assert_array_equal(valid,ar["valid_score"])
            for mode in MODES:
                b,gen,rec,gain=(ar[mode+"_"+k] for k in ("basis","early","recovery","gain"))
                if gen.shape!=(2,b.shape[1]+1,b.shape[1]+1) or rec.shape!=gen.shape[1:]:
                    raise ValueError("Hidden history or action lookup in shared recovery")
                z0=(early-ar["center"])@b
                np.testing.assert_allclose(z0,ar[mode+"_z0"])
                def act(z,mat):
                    return np.einsum("ij,...j->...i",mat[:-1,:-1],z)+mat[:-1,-1]
                cut=np.stack([act(z0,expm(rec)@expm(gen[a])) for a in (0,1)],axis=2)
                states={"open":cut}
                if scheme=="hold2":
                    states["swap_delta"]=z0[:,:,None]+(cut-z0[:,:,None])[::-1]
                for swap in ([False,True] if scheme=="hold2" else [False]):
                    value=obs[::-1] if swap else obs
                    expected=ar["center"][m]+cut@b[m].T
                    states["swap_obs15" if swap else "obs15"]=cut+np.where(np.isfinite(value),value-expected,0.)@gain
                for tag,state in states.items():
                    end=act(act(state,expm(1.5*rec)),expm(1.5*rec))
                    both=np.stack((state,end),axis=3)
                    method=mode+"_"+tag
                    np.testing.assert_allclose(ar["z_"+method],both,rtol=1e-7,atol=1e-8)
                    np.testing.assert_allclose(ar["pred_"+method],ar["center"]+both@b.T,rtol=1e-6,atol=1e-6)
                    paths+=1
            for key in (k for k in ar.files if k.startswith("pred_")):
                forecast=ar[key].astype(float)
                for j,u in enumerate(names[te]):
                    s=score[valid[j]]
                    for metric,value in risks(truth[j][...,s],forecast[j][...,s]).items():
                        np.testing.assert_allclose(ledger[scheme,number,u,key[5:],metric],value,atol=3e-7,rtol=3e-5)
                        checked+=1
            nfold+=1
    if checked!=len(ledger):
        raise ValueError("Incomplete audit of scores")
    report=dict(folds=nfold,unrolled_paths=paths,replayed_scores=checked,
                checked="Raw training-only signed operators including all off-diagonal donor pairs, eigenspaces, "
                        "equal rank, donor and platform isolation, marker support, shared start, single recovery "
                        "operator, same-history cross-donor exchanges, scored held outcomes and saved predictions.")
    (out/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    (verify if args.verify_only else estimate)(args.panel,args.out)
