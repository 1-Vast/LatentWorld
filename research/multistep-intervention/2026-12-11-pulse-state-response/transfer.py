"""Apply the frozen binary-schedule models to dated, minute-resolved pulse experiments."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import pulse_flow


METHODS = ("carry","additive","state_jump","interval","fir")
LAGS = np.array([1,5,11])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline(y):
    """Median of at least five actual measurements without filling absent histories."""
    out = np.full(len(y),np.nan)
    ok = np.isfinite(y).sum(axis=1)>=5
    if ok.any():
        out[ok] = np.nanmedian(y[ok],axis=1)
    return out


def match(pulses,last):
    pairs = []
    used = set()
    for i in range(2,len(pulses)):
        t = int(pulses[i])
        if t+9>last or (i+1<len(pulses) and pulses[i+1]-t<10):
            continue
        d = int(t-pulses[i-1])
        previous_gap = pulses[i-1]-pulses[i-2]
        candidates=[]
        for j in range(1,len(pulses)-1):
            sham = int(pulses[j]+d)
            if sham<11 or sham+9>=pulses[j+1] or sham in used or abs(sham-t)>240:
                continue
            candidates.append((abs(previous_gap-(pulses[j]-pulses[j-1])),abs(t-sham),sham))
        if candidates and t>=11:
            sham=min(candidates)[-1]
            used.add(sham)
            pairs.append((t,sham,d))
    return pairs


def macro_curve(rows):
    return np.mean([item.mean(axis=0) for item in rows],axis=0)


def open_scores(weights,field,name,out):
    y,u=field["y"],field["light"]
    pulses=np.flatnonzero(u); first,last=pulses[[0,-1]]
    fixed=baseline(y[:,max(0,first-11):first])
    tracks=field["track"]
    registry={}; bank={}
    for t in range(first,last-118,40):
        if t<11 or t+119>last:continue
        hist=y[:,t-LAGS]
        truth=y[:,t:t+120]
        past=pulses[pulses<t]
        gap=t-past[-1] if len(past) else np.inf
        local=baseline(y[:,t-11:t])
        # All compared horizons and methods use identical, actually measured cell paths.
        available=np.isfinite(hist).all(axis=1)&np.isfinite(truth).all(axis=1)
        for policy,b,mask in (("fixed",fixed,available&np.isfinite(fixed)),("local",local,available&np.isfinite(local)),
                ("local_matched_fixed",local,available&np.isfinite(local)&np.isfinite(fixed)),
                ("fixed_matched_local",fixed,available&np.isfinite(local)&np.isfinite(fixed))):
            ids=np.flatnonzero(mask)
            if not len(ids):continue
            key=f"{policy}_{t}"
            labels=registry.setdefault(policy,[])
            labels.append(key)
            bank[key+"_track"]=tracks[ids];bank[key+"_truth"]=truth[ids]
            bank[key+"_state_inputs"]=hist[ids];bank[key+"_baseline"]=b[ids];bank[key+"_gap"]=np.array(gap)
            bank[key+"_actions"]=u[t:t+120]
            for method in METHODS:
                output=pulse_flow.predict(weights,hist[ids],b[ids],u[t:t+120],gap,method)
                assert output.shape==(len(ids),120) and np.isfinite(output).all()
                bank[key+"_"+method]=output
    summary={}
    for policy,keys in registry.items():
        scores={}
        for method in METHODS:
            rows=[(bank[k+"_"+method]-bank[k+"_truth"])**2 for k in keys]
            mse=macro_curve(rows)
            scores[method]={}
            for h in (80,120):
                scores[method][str(h)]={"curve_rmse":float(np.sqrt(mse[:h].mean())),
                    "last10_rmse":float(np.sqrt(mse[h-10:h].mean()))}
        summary[policy]=dict(windows=len(keys),cell_windows=sum(len(bank[k+"_truth"]) for k in keys),
                             distinct_tracks=len(set(np.concatenate([bank[k+"_track"] for k in keys]))),scores=scores)
    np.savez_compressed(out/(name+"_open.npz"),**bank)
    return summary


def branch_scores(weights,field,name,out):
    y,u=field["y"],field["light"]
    times=field["time"];pulses=np.flatnonzero(u)
    pairs=match(pulses,len(u)-1)
    fixed=baseline(y[:,max(0,pulses[0]-11):pulses[0]])
    on=np.zeros(10,dtype=int);on[0]=1
    off=np.zeros_like(on)
    bank={};registry={};coverage=[]
    for pair,(t,s,d) in enumerate(pairs):
        assert u[t]==1 and not u[t+1:t+10].any() and not u[s:s+10].any()
        assert t-pulses[pulses<t][-1]==s-pulses[pulses<s][-1]==d
        # Both baseline policies use this common time mask. Keep the originally assigned pair ID.
        disjoint=abs(t-s)>=21
        entry=dict(pair_id=pair,t=int(times[t]),sham=int(times[s]),gap=int(d),
                   history_disjoint_from_opposite_target=disjoint,shared_complete_tracks=None)
        coverage.append(entry)
        if not disjoint:continue
        ht,hs=y[:,t-LAGS],y[:,s-LAGS]
        yt,ys=y[:,t:t+10],y[:,s:s+10]
        have=np.isfinite(np.column_stack((ht,hs,yt,ys))).all(axis=1)
        bt,bs=baseline(y[:,t-11:t]),baseline(y[:,s-11:s])
        entry["shared_complete_tracks"]=int(have.sum())
        for policy,b1,b2 in (("fixed",fixed,fixed),("local",bt,bs)):
            ids=np.flatnonzero(have&np.isfinite(b1)&np.isfinite(b2))
            if not len(ids):continue
            k=f"{policy}_{pair}";registry.setdefault(policy,[]).append(k)
            bank[k+"_track"]=field["track"][ids];bank[k+"_event"]=np.array([times[t],times[s],d])
            bank[k+"_event_hist"]=ht[ids];bank[k+"_sham_hist"]=hs[ids]
            bank[k+"_event_base"]=b1[ids];bank[k+"_sham_base"]=b2[ids]
            bank[k+"_event_truth"]=yt[ids];bank[k+"_sham_truth"]=ys[ids]
            bank[k+"_truth"]=(yt[ids]-ht[ids,:1])-(ys[ids]-hs[ids,:1])
            bank[k+"_pretrend"]=((ht[ids,:1]-ht[ids,1:])-(hs[ids,:1]-hs[ids,1:]))
            for method in METHODS:
                delta=[]
                for hist,b in ((ht,b1),(hs,b2)):
                    pulse=pulse_flow.predict(weights,hist[ids],b[ids],on,d,method)
                    sham=pulse_flow.predict(weights,hist[ids],b[ids],off,d,method)
                    delta.append(pulse-sham)
                bank[k+"_"+method]=(delta[0]+delta[1])/2
    summary={}
    for policy,keys in registry.items():
        observed=np.stack([bank[k+"_truth"].mean(axis=0) for k in keys])
        scores={}
        for method in METHODS:
            pred=np.stack([bank[k+"_"+method].mean(axis=0) for k in keys])
            err=pred-observed
            scores[method]=dict(pair_curve_rmse=float(np.sqrt((err**2).mean())),
                mean_curve_rmse=float(np.sqrt((err.mean(axis=0)**2).mean())),
                centered_pair_rmse=float(np.sqrt(((err-err.mean(axis=0))**2).mean())),
                mean_curve=pred.mean(axis=0).tolist())
        summary[policy]=dict(pairs=len(keys),cell_pairs=sum(len(bank[k+"_truth"]) for k in keys),
            gap_range=[int(min(bank[k+"_event"][2] for k in keys)),int(max(bank[k+"_event"][2] for k in keys))],
            observed_curve=observed.mean(axis=0).tolist(),
            mean_pretrend_4_and_10_min=macro_curve([bank[k+"_pretrend"] for k in keys]).tolist(),
            rms_pair_pretrend_4_and_10_min=np.sqrt(np.mean(np.stack([bank[k+"_pretrend"].mean(axis=0)
                for k in keys])**2,axis=0)).tolist(),scores=scores)
    np.savez_compressed(out/(name+"_branches.npz"),**bank)
    return dict(proposed_pairs=coverage,evaluated=summary,
                cross_target_excluded=sum(not p["history_disjoint_from_opposite_target"] for p in coverage))


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    manifest={}
    with np.load(args.weights,allow_pickle=False) as weights:
        for path in sorted(args.fields):
            with np.load(path,allow_pickle=False) as f:
                field={k:f[k] for k in ("y","light","track","time")}
            y,u,clock=field["y"],field["light"],field["time"]
            assert y.shape==(len(field["track"]),len(clock)) and np.all(np.diff(clock)==1)
            assert np.isin(u,(0,1)).all() and u.sum()>=3 and len(u)==len(clock)
            if path.stem in manifest:raise ValueError("Non-unique experimental field")
            print(path.stem,flush=True)
            manifest[path.stem]=dict(input_sha=sha(path),pulses=int(u.sum()),tracks=len(y),
                open=open_scores(weights,field,path.stem,args.out),branch=branch_scores(weights,field,path.stem,args.out))
    (args.out/"summary.json").write_text(json.dumps(dict(weights_sha=sha(args.weights),fields=manifest),
                                              indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields",type=Path,nargs="+",required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
