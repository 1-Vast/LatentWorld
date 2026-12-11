"""Real-time fading histories with a measured-order interaction rank."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np


TAU=np.array([1.8, 5., 15., 45.])
AGE=np.array([4., 12., 35.])
KNOTS=np.r_[0, np.arange(2,22,2), np.arange(24,73,6), 90, 120]
WORDS=("1011","1010","0111","0110")
MATCHED=("1010","1001","0110","0101")
SIGN=np.array([1,-1,-1,1])
RANKS=("additive","rank1","rank2","full","last_gap")


@dataclass
class Field:
    name: str
    times: np.ndarray
    y: np.ndarray
    light: np.ndarray


def read(path, prefix="", name=None):
    with np.load(path,allow_pickle=False) as f:
        t,y,light=(f[prefix+k] for k in ("time","y","light"))
        assert len(np.unique(f[prefix+"track"]))==len(y)
    assert np.all(np.diff(t)==1) and len(t)==len(light) and len(t)==y.shape[1]
    pulse=np.flatnonzero(light)
    ix=np.arange(max(0,pulse[0]-12),pulse[0])
    ok=np.isfinite(y[:,ix]).sum(1)>=min(5,len(ix))
    y=y[ok].astype(float)
    y-=np.nanmedian(y[:,ix],axis=1,keepdims=True)
    return Field(name or path.stem,t,y,light.astype(bool))


def load_binary(folder, legacy, downloaded):
    data={}
    for p in sorted(folder.glob("binary_rep*.csv.npz")):
        _,r,v,w=p.name.split(".")[0].split("_")
        data[int(r[3:]),int(w[6:]),int(v[3:])]=read(p)
    for p in sorted(downloaded.glob("binary_rep*.npz")):
        _,r,v,w=p.stem.split("_")
        data[int(r[3:]),int(w[6:]),int(v[3:])]=read(p)
    for name, view, reps in (("panel",1,range(1,6)),("complement-panel",2,(4,5))):
        for r in reps:
            if (r,10,view) not in data:
                data[r,10,view]=read(legacy/(name+".npz"),f"r{r}_",f"legacy_{r}_{view}")
    return {k:(v,data[k[0],k[1],2]) for k,v in data.items() if k[2]==1 and (k[0],k[1],2) in data}


def elapsed(light, last_only=False):
    t=np.arange(len(light))
    events=np.flatnonzero(light)
    past=events[:,None]-events
    trace=np.exp(-np.maximum(past,0)[...,None]/AGE)*(past>0)[...,None]
    each=trace[np.arange(len(events)),np.maximum(np.arange(len(events))-1,0)] if last_only else trace.sum(1)
    delta=t[:,None]-events
    decay=np.exp(-np.maximum(delta,0)[...,None]/TAU)*(delta>=0)[...,None]
    coarse=np.diff(decay,axis=-1)
    main=coarse.sum(1)
    interaction=np.einsum("tei,ej->tij",coarse,each)
    tent=np.stack([np.interp(delta,KNOTS,np.eye(len(KNOTS))[i],left=0.,right=0.)
                   for i in range(len(KNOTS))],axis=-1)
    flex=np.column_stack((tent.sum(1),np.einsum("tei,ej->tij",tent,each).reshape(len(t),-1)))
    return np.column_stack((main,interaction.reshape(len(t),-1))),flex


def aligned_word_mask(light):
    mask=np.ones(len(light),bool)
    removed={}
    for period in (3,10,15):
        hits=0
        for i in range(len(light)-4*period+1):
            w=light[i:i+4*period]
            bits="".join(str(int(q)) for q in w[::period])
            if bits in (*WORDS,*MATCHED) and w.sum()==w[::period].sum():
                mask[i+(3 if bits in WORDS else 2)*period:i+4*period]=False
                hits+=1
        removed[str(period)]=hits
    return mask,removed


def design(fields):
    archive=[]
    for f in fields:
        A,X=elapsed(f.light)
        G,_=elapsed(f.light,last_only=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            y=np.nanmean(f.y,axis=0)
        m,hits=aligned_word_mask(f.light)
        take=np.isfinite(y)&~f.light&m
        archive.append((A[take],X[take],y[take],G[take],
                        dict(name=f.name, retained_minutes=int(take.sum()), excluded_word_hits=hits)))
    x=np.concatenate([d[0] for d in archive])
    flex=np.concatenate([d[1] for d in archive])
    y=np.concatenate([d[2] for d in archive])
    variance_weights=np.concatenate([np.full(len(d[2]),1/(len(archive)*len(d[2]))) for d in archive])
    return x, flex, y, variance_weights, np.concatenate([d[3] for d in archive]), [d[4] for d in archive]


def solve(x,y,w,penalty):
    return np.linalg.solve(x.T@(w[:,None]*x)+penalty,x.T@(w*y))


def fit(fields):
    X,F,y,w,G,meta=design(fields)
    a,z=X[:,:3],X[:,3:].reshape(-1,3,3)
    reg=max(.008*np.mean(w@X**2),1e-9)
    full=solve(X,y,w,reg*np.eye(12))
    models=dict(additive=np.r_[solve(a,y,w,reg*np.eye(3)),np.zeros(9)],full=full)
    _,_,v=np.linalg.svd(full[3:].reshape(3,3),full_matrices=False)
    obj={}
    for rank in (1,2):
        opts=[]
        for initial in (v.T[:,:rank],np.eye(3)[:,:rank],np.eye(3)[:,3-rank:]):
            right=initial
            for _ in range(34):
                # For fixed right factor, the penalty is exactly ||UV^T||^2.
                ex=np.column_stack((a,(z@right).reshape(len(z),-1)))
                L=np.eye(3+3*rank)
                L[3:,3:]=np.kron(np.eye(3),right.T@right)
                lin=solve(ex,y,w,reg*(L+1e-9*np.eye(len(L))))
                left=lin[3:].reshape(3,rank)
                ex=np.column_stack((a,(z.transpose(0,2,1)@left).reshape(len(z),-1)))
                L[3:,3:]=np.kron(np.eye(3),left.T@left)
                q=solve(ex,y,w,reg*(L+1e-9*np.eye(len(L))))
                mix=left@q[3:].reshape(3,rank).T
                _,_,sv=np.linalg.svd(mix,full_matrices=False)
                right=sv.T[:,:rank]
            vec=np.r_[q[:3],mix.ravel()]
            opts.append((float(w@((X@vec-y)**2)+reg*np.dot(vec,vec)),vec))
        loss,val=min(opts,key=lambda x:x[0])
        models[f"rank{rank}"]=val
        obj[f"rank{rank}"]=loss
    scale=np.sqrt(np.maximum(w@F**2,1e-6))
    models["direct_fir"]=solve(F/scale,y,w,.012*np.eye(F.shape[1]))/scale
    models["last_gap"]=solve(G,y,w,reg*np.eye(12))
    return models,meta,obj


def shared(light, p, erase_at=None, last_only=False):
    """Carry only seven evolving values, with a fixed readout."""
    lift=np.diff(np.eye(len(TAU)),axis=1)
    B=p[3:].reshape(3,3)
    constant=lift@p[:3]
    linear=lift@B
    s,r=np.zeros(len(AGE)),np.zeros(len(TAU))
    dr,ds=np.exp(-1/TAU),np.exp(-1/AGE)
    out=np.zeros((len(light),len(TAU)+len(AGE)))
    for t,event in enumerate(light):
        r=r*dr
        s=s*ds
        if event:
            r=r+constant+linear@s
            s=np.ones_like(s) if last_only else s+1.
        if t==erase_at:
            s=np.zeros_like(s)
        out[t]=np.r_[r,s]
    return out


def predictions(f, params, erase_at):
    design, flexible=elapsed(f.light)
    only,_=elapsed(f.light,last_only=True)
    result={"direct_fir":flexible@params["direct_fir"]}
    states={}
    for mode in RANKS:
        state=shared(f.light,params[mode],last_only=mode=="last_gap")
        signal=state[:,:len(TAU)].sum(1)
        np.testing.assert_allclose(signal,(only if mode=="last_gap" else design)@params[mode],atol=1e-11,rtol=0)
        states[mode]=state
        result[mode]=signal
    result["rank2_erase_trace"]=shared(f.light,params["rank2"],erase_at)[:,:len(TAU)].sum(1)
    return result,states


def estimate_update(f, prior, cut):
    indices=np.arange(cut-5,cut+1)
    use=np.isfinite(f.y[:,indices]).all(1)
    residual=f.y[use][:,indices].mean(0)-prior[indices]
    lag=cut-indices
    C=np.exp(lag[:,None]/TAU)
    # A minimum-norm correction in the shared response coordinates.
    δ=np.linalg.solve(C.T@C+.15*np.eye(len(TAU)),C.T@residual)
    gain=np.exp(-(np.arange(len(f.light))-cut).clip(min=0)[:,None]/TAU)@δ
    flow=prior+np.where(np.arange(len(f.light))>=cut,gain,0.)
    carry=prior+np.where(np.arange(len(f.light))>=cut,residual[-1],0.)
    return flow,carry,δ,int(use.sum()),f.y[use,cut].mean()


def evaluate_pair(first,second,w,params):
    assert np.array_equal(first.times[:min(len(first.times),len(second.times))],
                          second.times[:min(len(first.times),len(second.times))])
    rising=np.concatenate([np.flatnonzero(f.light) for f in (first,second)])
    start=int(rising.min())
    slots=start+w*np.arange(19)
    np.testing.assert_array_equal(np.sort(rising),slots)
    a,b=first.light[slots],second.light[slots]
    assert np.all(a^b)
    baseline=start-1
    mid=start+4*w-1
    idx=np.arange(start,start+16*w)
    idx=idx[~np.isin(idx,slots)]
    actual,results,saved=[],[],{}
    analysis={}
    for role, f in enumerate((first,second)):
        m,st=predictions(f,params,mid)
        flow,carry,δ,n,terminus=estimate_update(f,m["rank2"],mid)
        m["rank2_updated"]=flow
        m["direct_fir_updated"]=m["direct_fir"]+np.where(np.arange(len(f.light))>=mid,
             (terminus-m["direct_fir"][mid]),0.)
        m["rank2_observed_carry"]=carry
        # Complete on the two paired score grids, with pre-cut observation budget matched.
        q=np.r_[baseline,np.arange(mid-5,mid+1),idx]
        keep=np.isfinite(f.y[:,q]).all(1)
        x=(f.y[keep][:,idx]-f.y[keep,baseline,None])
        if len(x)<4:
            raise ValueError(f"Insufficient complete tracks at {f.name}")
        actual.append(x)
        results.append({n:y[idx]-y[baseline] for n,y in m.items()})
        saved[f"role{role}_params_cut_before"]=st["rank2"][baseline]
        saved[f"role{role}_params_cut_mid"]=st["rank2"][mid]
        saved[f"role{role}_update"]=δ
        saved[f"role{role}_history"]=f.light.copy()
        saved[f"role{role}_actual"]=x
        analysis[f"role{role}"]=dict(name=f.name,scored_cells=len(x),update_cells=n)
    true=actual[0].mean(0)-actual[1].mean(0)
    contrast={k:results[0][k]-results[1][k] for k in results[0]}
    scores={}
    for s in (2,8,16):
        keep=(idx>=start+(0 if s==2 else (s//2)*w))&(idx<start+s*w)
        counts=[int(a[:s].sum()),int(b[:s].sum())]
        np.testing.assert_equal(counts,[s//2,s//2])
        last=keep&(idx>=start+(s-1)*w)
        scores[str(s)]=dict(pulses=counts,scored_minutes=int(keep.sum()),actual_rms=float(np.sqrt(np.mean(true[keep]**2))),
            by_model={m:dict(branch_rmse=float(np.sqrt(np.mean((v[keep]-true[keep])**2))),
                last_slot_rmse=float(np.sqrt(np.mean((v[last]-true[last])**2)))) for m,v in contrast.items()})
    saved.update(index=idx,origin=baseline,mid=mid,slots=slots,true=true,
                 **{"pred_"+k:v for k,v in contrast.items()})
    return dict(start=int(first.times[start]),by_role=analysis,scores=scores),saved


def choose_words(light,slots,words):
    options={n:[] for n in words}
    for j in range(len(slots)-3):
        bits="".join(str(int(v)) for v in light[slots[j:j+4]])
        if bits in options:
            options[bits].append(j)
    if any(not x for x in options.values()):
        return None
    return min(product(*(options[key] for key in words)),key=lambda q:(max(q)-min(q),sum(q),q))


def factorial(f,w,params,slots,words,cut_slot):
    # Candidate segments are derived from the registered light table, not from the reporter.
    chosen=choose_words(f.light,slots,words)
    if chosen is None:
        raise ValueError(f"Cannot recover order factorial in {f.name}.")
    events=slots[np.array(chosen)+cut_slot]
    offsets=np.arange(1,(4-cut_slot)*w)
    offsets=offsets[offsets%w!=0]
    when=events[:,None]+offsets[None]
    before=events-1
    keep=np.isfinite(f.y[:,np.r_[before,when.ravel()]]).all(1)
    if keep.sum()<4:
        raise ValueError(f"Insufficient factorial measurement in {f.name}")
    Δ=(f.y[keep][:,when]-f.y[keep][:,before,None])
    truth=np.einsum("btm,t->bm",Δ,SIGN).mean(0)
    pred,_=predictions(f,params,-1)
    compound={k:(y[when]-y[before,None]).T@SIGN for k,y in pred.items()}
    erased=[]
    for origin, targets in zip(before,when):
        response=shared(f.light,params["rank2"],int(origin))[:,:len(TAU)].sum(1)
        erased.append(response[targets]-response[origin])
    compound["rank2_erase_trace"]=np.stack(erased).T@SIGN
    fitted={}
    synthetic=[]
    for b in words:
        protocol=np.zeros(4*w,bool)
        protocol[np.arange(4)*w]=[c=="1" for c in b]
        e=cut_slot*w+offsets
        X,F=elapsed(protocol)
        G,_=elapsed(protocol,last_only=True)
        direct={"direct_fir":F,"last_gap":G}
        synthetic.append({k:(direct.get(k,X)[e]-direct.get(k,X)[cut_slot*w-1])@p
                          for k,p in params.items()})
    controlled={k:np.stack([a[k] for a in synthetic]).T@SIGN for k in params}
    np.testing.assert_allclose(controlled["additive"],0,atol=1e-12,rtol=0)
    for k,v in compound.items():
        fitted[k]=dict(branch_rmse=float(np.sqrt(np.mean((v-truth)**2))))
    placebo_times=before[:,None]-np.arange(w-1,0,-1)
    ok=np.isfinite(f.y[:,np.r_[placebo_times.ravel(),before]]).all(1)&keep
    placebo=(f.y[ok][:,placebo_times]-f.y[ok][:,before,None]).mean(0).T@SIGN if ok.any() else np.zeros(w-1)
    return dict(factorial_rmse=fitted, cells=int(keep.sum()), words=list(words), starts=f.times[slots[list(chosen)]].tolist(),
                challenges=f.times[events].tolist(), sample_minutes=offsets.tolist(),placebo_cells=int(ok.sum()),
                pre_cut_measured_rms=float(np.sqrt(np.mean(placebo**2))),
                controlled_rms={k:float(np.sqrt(np.mean(v**2))) for k,v in controlled.items()},
                measured_rms=float(np.sqrt(np.mean(truth**2)))), \
           dict(real=truth,delta=Δ,when=when,before=before,light=f.light,events=events,placebo=placebo,**compound,
                **{f"isolated_{k}":v for k,v in controlled.items()})


def equal_gaps_probe(first,second,w,params):
    all_fields=(first,second)
    pulses=[np.flatnonzero(f.light)[:9] for f in all_fields]
    gaps=[np.diff(p) for p in pulses]
    np.testing.assert_array_equal(np.sort(gaps[0]),np.sort(gaps[1]))
    offset=[p-p[0] for p in pulses]
    assert offset[0][-1]==offset[1][-1]==16*w
    hist_cut=min(offset[0][1],offset[1][1])-1
    np.testing.assert_array_equal(offset[0][offset[0]<=hist_cut],offset[1][offset[1]<=hist_cut])
    actual,pred,placebo=[],[],[]
    saved={}
    for j,(f,p) in enumerate(zip(all_fields,pulses)):
        first_pulse,final=p[[0,-1]]
        cut=int(first_pulse+hist_cut)
        frames=final+np.arange(1,w)
        before=np.arange(cut-5,cut+1)
        ok=np.isfinite(f.y[:,np.r_[first_pulse-1,before,final-1,frames]]).all(1)
        if ok.sum()<4:
            raise ValueError(f"Too few complete tracks at {f.name}.")
        x=f.y[ok][:,frames]-f.y[ok,final-1,None]
        actual.append(x)
        early=f.y[ok][:,before]-f.y[ok,first_pulse-1,None]
        placebo.append(early.mean(0))
        m,st=predictions(f,params,final-1)
        new,carry,delta,eligible,last=estimate_update(f,m["rank2"],cut)
        m["rank2_updated"]=new
        m["rank2_observed_carry"]=carry
        m["direct_fir_updated"]=m["direct_fir"]+np.where(np.arange(len(f.light))>=cut,last-m["direct_fir"][cut],0.)
        pred.append({k:y[frames]-y[final-1] for k,y in m.items()})
        saved.update({f"view{j}_past":st["rank2"][cut],f"view{j}_challenge":st["rank2"][final-1],
            f"view{j}_delta":delta,f"view{j}_truth":x,f"view{j}_light":f.light,f"view{j}_probe":final,
            f"view{j}_init":first_pulse,f"view{j}_cut":cut,f"view{j}_observer_cells":eligible})
    truth=actual[0].mean(0)-actual[1].mean(0)
    contrast={k:pred[0][k]-pred[1][k] for k in pred[0]}
    np.testing.assert_array_equal(saved["view0_past"],saved["view1_past"])
    abs_kernel={k:float(np.sqrt(np.mean((v-truth)**2))) for k,v in contrast.items()}
    pre=float(np.sqrt(np.mean((placebo[0]-placebo[1])**2)))
    return dict(nominal_doses=[len(p) for p in pulses],relative_time=[o.tolist() for o in offset],
        equal_gap_multiset=np.sort(gaps[0]).tolist(),common_cut=hist_cut,cells=[len(a) for a in actual],
        common_prefix_last_six_rms=pre, measured_probe_rms=float(np.sqrt(np.mean(truth**2))),
        probe_rmse=abs_kernel),dict(real=truth,**contrast,**saved)


def outside(folder, params):
    views={}
    for f in sorted(folder.glob("*.npz")):
        field=read(f)
        m,_=predictions(field,params,-1)
        errors={k:[] for k in params}
        seen=[]
        actual=[]
        for start in range(np.flatnonzero(field.light)[0]-1,len(field.light)-41,29):
            targets=start+np.array([9,24,39])
            if field.light[start] or field.light[targets].any():
                continue
            good=np.isfinite(field.y[:,np.r_[start,targets]]).all(1)
            if good.sum()<4:
                continue
            truth=(field.y[good][:,targets]-field.y[good,start,None]).mean(0)
            seen.append(np.r_[start,targets])
            actual.append(truth)
            for mode in params:
                errors[mode].append((m[mode][targets]-m[mode][start]-truth)**2)
        if errors["rank2"]:
            protocol=np.array([[654,679,700],[823,844,869]])
            ids=np.searchsorted(field.times,protocol)
            np.testing.assert_array_equal(field.times[ids],protocol)
            assert field.light[ids].all()
            for v in ids:
                assert np.array_equal(np.flatnonzero(field.light[v[0]:v[-1]+7])+v[0],v)
            final=ids[:,-1]
            windows=final[:,None]+np.arange(1,7)[None]
            cut=final-1
            keep=np.isfinite(field.y[:,np.r_[cut,windows.ravel()]]).all(1)
            if keep.sum()<4:
                raise ValueError(f"Insufficient external pair at {field.name}")
            λ=(field.y[keep][:,windows]-field.y[keep][:,cut,None]).mean(0)
            pair=λ[0]-λ[1]
            branch={k:np.diff((m[k][windows]-m[k][cut,None]),axis=0).ravel()*-1 for k in params}
            views[field.name]=dict(windows=len(errors["rank2"]),squared={k:np.array(v) for k,v in errors.items()},
                pair=pair,branch=branch,pair_cells=int(keep.sum()),order_index=np.column_stack((cut,windows)),
                factual_index=np.stack(seen),factual_truth=np.stack(actual),light=field.light)
    return views


def safe(v):
    if isinstance(v,(np.generic,np.ndarray)):
        return v.tolist()
    raise TypeError(type(v))


def main(paths):
    paths.out.mkdir(parents=True,exist_ok=True)
    training=[read(p) for p in sorted(paths.irregular.glob("min*_optmean_rep*.npz"))]
    if len(training)!=4:
        raise ValueError("Expected four frozen irregular training dates.")
    fit_params,fit_details,loss=fit(training)
    masks=[dict(name=f.name,actual_min_gap=int(np.diff(f.times[f.light]).min())) for f in training]
    result={"training_support":fit_details,"irregular_clock":masks,"training_objectives":loss,
            "paired":{},"factorial":{},"ordered_nine":{},"external":{}}
    np.savez_compressed(paths.out/"weights.npz",**fit_params)
    fields=load_binary(paths.cached,paths.legacy,paths.fields)
    if not len(fields):
        raise ValueError("No acquisition with two actual complementary fields.")
    for (rep,w,_),(first,second) in sorted(fields.items()):
        name=f"d{rep}_p{w}"
        report,archive=evaluate_pair(first,second,w,fit_params)
        result["paired"][name]=report
        np.savez_compressed(paths.out/(name+"_paired.npz"),**archive)
        report,probe=equal_gaps_probe(first,second,w,fit_params)
        result["ordered_nine"][name]=report
        np.savez_compressed(paths.out/(name+"_ordered.npz"),**probe)
        slots=archive["slots"]
        result["factorial"][name]={}
        for view,f in enumerate((first,second),1):
            for tag,words,cut in (("common_last_gap",WORDS,3),("equal_dose",MATCHED,2)):
                score,values=factorial(f,w,fit_params,slots,words,cut)
                stem=f"{tag}_v{view}"
                result["factorial"][name][stem]=score
                np.savez_compressed(paths.out/f"{name}_{stem}.npz",**values)
    for t in (paths.beas,paths.beas/"rep2"):
        external=outside(t,fit_params)
        for day,z in external.items():
            key=f"{day}_v{2 if t.name=='rep2' else 1}"
            result["external"][key]=dict(windows=z["windows"],
                factual_rmse={k:np.sqrt(v.mean(axis=0)) for k,v in z["squared"].items()},
                ordered_three=dict(truth_rms=float(np.sqrt(np.mean(z["pair"]**2))),
                    cells=z["pair_cells"],rmse={k:float(np.sqrt(np.mean((p-z["pair"])**2))) for k,p in z["branch"].items()}))
            np.savez_compressed(paths.out/f"external_{key}.npz",**z["squared"],pair=z["pair"],
                                light=z["light"],order_index=z["order_index"],factual_index=z["factual_index"],
                                factual_truth=z["factual_truth"],
                                **{f"order_{k}":p for k,p in z["branch"].items()})
    (paths.out/"scores.json").write_text(json.dumps(result,indent=2,default=safe,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("cached","legacy","irregular","beas","fields","out"):
        p.add_argument("--"+opt,required=True,type=Path)
    main(p.parse_args())
