"""Causal assimilation of completed reporter responses into a scalar pulse susceptibility."""
import argparse
import json
from pathlib import Path

import numpy as np

import pulse_flow as flow
from transfer import baseline, match, sha


HALF=48.
SAMPLE=np.arange(5,9)
METHODS=("blind","own","swap","field","direct")


def pulse_records(f,w):
    y,u=f["y"],f["light"];times=np.flatnonzero(u);records={}
    ky,ka=w["rates"];kernel=flow.kernel(SAMPLE,ky,ka)
    for i,e in enumerate(times):
        if e<11 or e+8>=len(u) or u[e+1:e+9].any():continue
        hist=y[:,e+flow.OFF];b=baseline(y[:,e-11:e]);response=y[:,e+SAMPLE]
        ok=np.isfinite(hist).all(1)&np.isfinite(b)&np.isfinite(response).all(1)
        estimate=np.full(len(y),np.nan)
        if ok.any():
            gap=e-times[i-1] if i else np.inf
            base=flow.predict(w,hist[ok],b[ok],u[e:e+9],gap,"state_jump")[:,SAMPLE]
            estimate[ok]=(response[ok]-base)@kernel/(kernel@kernel)
        records[int(e)]=estimate
    return records


def landmark(f,registry,p,forbidden=()):
    y=f["y"];k=p+9
    if p not in registry:return None
    events=[e for e in registry if p-HALF<=e<=p and
            not any(e-11<=right and left<=e+8 for left,right in forbidden)]
    if p not in events:return None
    x=y[:,k+flow.OFF];b=baseline(y[:,p-11:p])
    m=np.zeros(len(y));n=np.zeros(len(y),int);last=e0=events[0]+8
    for e in events:
        obs=registry[e];now=e+8;ok=np.isfinite(obs)
        m*=.5**((now-last)/HALF);m[ok]=.5*m[ok]+.5*obs[ok];n+=ok;last=now
    assert e0<=last==k-1
    good=np.isfinite(x).all(1)&np.isfinite(b)&np.isfinite(registry[p])
    use=np.flatnonzero(good)
    if len(use)<2:return None
    other=np.full(len(y),-1,int);other[use]=np.roll(use,1)
    return dict(k=k,x=x,b=b,m=m,good=good,other=other,n=n,past=np.array(events,int),
                m_swap=m[np.maximum(other,0)],m_field=np.full(len(y),m[use].mean()))


def factors(w,light):
    # Derivative w.r.t. one unit of susceptibility at the last observed frame.
    # The frozen field is affine, so this response is exact even across multiple jumps.
    ky,ka=w["rates"];c=w["state_jump_beta"][-1];g=a=0.;shared=[];direct=np.zeros(len(light))
    for j,on in enumerate(light):
        g=np.exp(-ky)*g+flow.kernel(1.,ky,ka)*a;a=np.exp(-ka)*a
        if on:
            signal=.5**((j+1)/HALF)
            a+=c*g+signal
            direct[j:]+=signal*flow.kernel(np.arange(len(light)-j),ky,ka)
        shared.append(g)
    if np.sum(light)<=1:np.testing.assert_allclose(shared,direct,atol=1e-12)
    return np.asarray(shared),direct


def paths(w,L,ids,light):
    blind=flow.predict(w,L["x"][ids],L["b"][ids],light,9,"state_jump")
    shared,direct=factors(w,light)
    return dict(blind=blind,own=L["m"][ids,None]*shared,swap=L["m_swap"][ids,None]*shared,
                field=L["m_field"][ids,None]*shared,direct=L["m"][ids,None]*direct)


def paired(f,w,registry):
    y,u=f["y"],f["light"]
    for t,s,d in match(np.flatnonzero(u),len(u)-1):
        # For paired contrasts neither target's measured response may enter either history.
        forbidden=((t,t+9),(s,s+9))
        anchors=[landmark(f,registry,j-d,forbidden) for j in (t,s)]
        if any(L is None for L in anchors):continue
        Lt,Ls=anchors
        shared=np.flatnonzero(Lt["good"]&Ls["good"])
        if len(shared)<2:continue
        # Use the same other cell on both arms. The permutation uses only compatible histories.
        for L in anchors:
            L["other"][shared]=np.roll(shared,1)
            L["m_swap"][shared]=L["m"][np.roll(shared,1)]
        truth=(y[:,t:t+10]-y[:,t-1,None])-(y[:,s:s+10]-y[:,s-1,None])
        ids=np.flatnonzero(Lt["good"]&Ls["good"]&np.isfinite(truth).all(1))
        if len(ids)<2:continue
        pieces=[];facts=[];meta=dict(target_index=t,sham_index=s,gap=d,tracks=f["track"][ids])
        for name,q,L in zip(("event","sham"),(t,s),anchors):
            k=L["k"];ix=q-k
            plan=u[k:q+10].copy()
            assert ix==d-9 and not plan[:ix].any() and not plan[ix+1:].any()
            arms=[]
            for a in (0,1):
                plan[ix]=a
                arms.append({method:v[:,ix:] for method,v in paths(w,L,ids,plan).items()})
            pieces.append({method:arms[1][method]-arms[0][method] for method in METHODS})
            facts.append(arms[1 if name=="event" else 0])
            meta.update({name+"_cut":k,name+"_past_index":L["past"],name+"_memory":L["m"][ids],
                         name+"_past_count":L["n"][ids],name+"_swap_track":f["track"][L["other"][ids]],
                         name+"_common_memory":L["m_field"][ids],name+"_cut_hist":L["x"][ids],
                         name+"_base":L["b"][ids],name+"_truth":y[ids,q:q+10],
                         name+"_if_pulse_blind":arms[1]["blind"],name+"_if_sham_blind":arms[0]["blind"],
                         name+"_if_pulse_unit_own":arms[1]["own"],name+"_if_sham_unit_own":arms[0]["own"]})
        np.testing.assert_array_equal(meta["event_swap_track"],meta["sham_swap_track"])
        pred={m:(pieces[0][m]+pieces[1][m])/2 for m in METHODS}
        np.testing.assert_allclose(pred["own"],pred["direct"],atol=1e-12)
        yield truth[ids],pred,meta,facts


def gain(training):
    values=[]
    for f,w,registry in training:
        group=[]
        for truth,b,_,_ in paired(f,w,registry):
            residual=truth-b["blind"];v=b["own"]
            residual=residual-residual.mean(0);v=v-v.mean(0)
            group.append([np.mean(v*residual),np.mean(v*v)])
        if group:values.append(np.mean(group,axis=0))
    if len(values)!=len(training):raise ValueError("Each training repeat needs at least one admissible pair")
    num,den=np.mean(values,axis=0)
    if den<=0:raise ValueError("Training pairs contain no personal amplitude variation")
    return float(np.clip(num/(1.1*den),0,1)),np.asarray(values)


def score(truth,forecasts):
    # Equal weight per physical pair/window. Heterogeneity is centered within each event and minute.
    arr=[]
    for y,p in zip(truth,forecasts):
        e=p-y;c=e-e.mean(0);cy=y-y.mean(0)
        arr.append([np.mean(e*e),np.mean(e.mean(0)**2),np.mean(c*c),np.mean(cy*cy)])
    vals=np.mean(arr,axis=0)
    return dict(rmse=float(np.sqrt(vals[0])),mean_curve_rmse=float(np.sqrt(vals[1])),
                between_cell_rmse=float(np.sqrt(vals[2])),centered_mse=float(vals[2]),centered_null_mse=float(vals[3]),
                centered_r2=float(1-vals[2]/vals[3]) if vals[3]>0 else None)


def final(b,eta):
    return {m:(b["blind"] if m=="blind" else b["blind"]+eta*b[m]) for m in METHODS}


def evaluate(f,w,eta,dest):
    y,u=f["y"],f["light"];clock=f["time"];reg=pulse_records(f,w)
    archive=dict(time=clock,light=u,track=f["track"],history_pulse_index=np.array(list(reg),int),
                 history_pulse_error=np.array(list(reg.values())))
    results={};groups={}
    def record(key,labels,truth,pred,meta):
        archive.update({key+"_"+k:v for k,v in {**meta,"truth":truth,**pred}.items()})
        for label in labels:
            groups.setdefault(label,[]).append((truth,pred))
    for i,(truth,b,meta,facts) in enumerate(paired(f,w,reg)):
        prefix="pair"+str(i)
        gap=meta["gap"];n=np.minimum(meta["event_past_count"],meta["sham_past_count"])
        combined=final(b,eta)
        record(prefix,["paired/all","paired/gap_le48" if gap<=48 else "paired/gap_gt48"],truth,combined,meta)
        for name,sel in (("one",n==1),("at_least_two",n>=2)):
            if sel.sum()>=2:groups.setdefault("paired/prior_"+name,[]).append((truth[sel],{k:v[sel] for k,v in combined.items()}))
        for name,arm in zip(("event","sham"),facts):
            actual=meta[name+"_truth"];pred=final(arm,eta)
            record(prefix+"_"+name,["factual/"+name],actual,pred,{})
            if name=="sham":
                for m in METHODS:np.testing.assert_array_equal(pred[m],pred["blind"])
    for p in reg:
        L=landmark(f,reg,p)
        if L is None:continue
        k=L["k"]
        if k+48>len(u):continue
        plan=u[k:k+48];truth=y[:,k:k+48]-y[:,k-1,None]
        ids=np.flatnonzero(L["good"]&np.isfinite(truth).all(1))
        if len(ids)<2:continue
        forecasts=final(paths(w,L,ids,plan),eta)
        forecasts={m:v-y[ids,k-1,None] for m,v in forecasts.items()}
        count=int(plan.sum());label=("none" if count==0 else "one" if count==1 else "two_or_more")
        record("roll"+str(p),["roll48/"+label,"roll48/all"],truth[ids],forecasts,
               dict(past_index=L["past"],cut=k,tracks=f["track"][ids],memory=L["m"][ids],count=L["n"][ids],
                    swap_track=f["track"][L["other"][ids]],common_memory=L["m_field"][ids],cut_hist=L["x"][ids],base=L["b"][ids]))
    for label,items in groups.items():
        truth=[v[0] for v in items]
        results[label]=dict(windows=len(items),cell_windows=sum(map(len,truth)),
                            scores={m:score(truth,[p[m] for _,p in items]) for m in METHODS})
    results["coverage"]=dict(pulses=int(u.sum()),tracked_cells=len(y),eligible_history_pulses=len(reg),
        proposed_pairs=len(match(np.flatnonzero(u),len(u)-1)),scored_pairs=len(groups.get("paired/all",[])),
        complete_open48_windows=len(groups.get("roll48/all",[])))
    np.savez_compressed(dest,**archive)
    return results


def source(panel,repeat):
    return {k:panel[f"r{repeat}_{k}"] for k in ("time","y","light","track")}


def main(a):
    a.out.mkdir(exist_ok=True,parents=True)
    with np.load(a.weights,allow_pickle=False) as obj:w={k:obj[k] for k in obj.files}
    summary=dict(weights_sha=sha(a.weights),training={},test={})
    with np.load(a.legacy/"panel.npz",allow_pickle=False) as raw:
        fitting=[]
        for r in (1,2,3):
            f=source(raw,r);reg=pulse_records(f,w);fitting.append((f,w,reg))
        eta,stats=gain(fitting)
        np.savez_compressed(a.out/"gain.npz",gain=eta,centered_train_moments=stats,train_repeats=[1,2,3],
                            half_life=HALF,observation_offsets=SAMPLE)
        num,den=stats.mean(0)
        summary["training"]=dict(gain=eta,signed_unconstrained=float(num/den),
                repeat_moments=stats.tolist(),source_sha=sha(a.legacy/"panel.npz"))
        for r in (4,5):
            key=f"binary_r{r}_v1";summary["test"][key]=evaluate(source(raw,r),w,eta,a.out/(key+".npz"))
    with np.load(a.legacy/"complement-panel.npz",allow_pickle=False) as raw:
        summary["complement_source_sha"]=sha(a.legacy/"complement-panel.npz")
        for r in (4,5):
            key=f"binary_r{r}_v2";summary["test"][key]=evaluate(source(raw,r),w,eta,a.out/(key+".npz"))
    summary["external_sha"]={}
    for path in a.fields:
        key=path.stem
        if key in summary["test"]:raise ValueError("Duplicate field identifier")
        with np.load(path,allow_pickle=False) as raw:f={k:raw[k] for k in ("y","time","track","light")}
        assert np.all(np.diff(f["time"])==1) and len(set(f["track"]))==len(f["track"])
        assert f["y"].shape==(len(f["track"]),len(f["time"])) and np.isin(f["light"],[0,1]).all()
        summary["test"][key]=evaluate(f,w,eta,a.out/(key+".npz"));summary["external_sha"][key]=sha(path)
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("legacy","weights","out"):parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--fields",nargs="*",default=[],type=Path)
    main(parser.parse_args())
