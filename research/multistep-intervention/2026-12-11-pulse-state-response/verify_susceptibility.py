"""Independently replay archived susceptibility updates, sufficient statistics, and scoring."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from verify_pulse import Audit, Frozen, factual_pairs, median, near, sha


M=("blind","own","swap","field","direct")
LAG=np.array([1,5,11])


def impulse(model,minutes):
    return np.array([np.linalg.matrix_power(model.F,int(t))[0,1] for t in minutes])


def field_events(f,model):
    y,u=f["y"],f["light"];off=np.arange(5,9)
    events=np.flatnonzero(u);obs={}
    k=impulse(model,off)
    for j,e in enumerate(events):
        if e<11 or e+8>=len(u) or np.any(u[e+1:e+9]):continue
        b=median(y[:,e-11:e]);x=y[:,e-LAG];actual=y[:,e+off]
        sel=np.flatnonzero(np.isfinite(np.c_[b,x,actual]).all(1))
        err=np.full(len(y),np.nan)
        if len(sel):
            forecast,_=model.run("state_jump",x[sel],b[sel],u[e:e+9],e-events[j-1] if j else np.inf)
            err[sel]=(actual[sel]-forecast[:,off])@k/np.sum(k*k)
        obs[int(e)]=err
    return obs


def prior(y,obs,p,targets=()):
    if p not in obs:return None
    cut=p+9
    events=[e for e in obs if 0<=p-e<=48 and all(e+8<t or e-11>t+9 for t in targets)]
    if p not in events:return None
    hist=y[:,cut-LAG];base=median(y[:,p-11:p])
    assert all(e+8<cut for e in events)
    # Closed form: a contribution is halved once at its acquisition and once at every later observed update.
    records=np.asarray([obs[e] for e in events]);good=np.isfinite(records)
    later=np.cumsum(good[::-1],axis=0)[::-1]
    kernel=2.**((np.asarray(events)-p)/48)[:,None]*2.**(-later)
    memory=np.sum(np.where(good,records,0.)*kernel,axis=0)
    usable=np.flatnonzero(np.isfinite(np.c_[hist,base,obs[p]]).all(1))
    if len(usable)<2:return None
    return dict(k=cut,history=hist,base=base,events=np.array(events),memory=memory,used=usable,
                count=good.sum(0),field=memory[usable].mean())


def forecasts(model,L,ids,donors,light):
    raw,_=model.run("state_jump",L["history"][ids],L["base"][ids],light,9)
    h=impulse(model,np.arange(len(light)));feedback=np.zeros(len(light));direct=np.zeros(len(light))
    for t in np.flatnonzero(light):
        s=2.**(-(t+1)/48)
        # The Volterra sum at this impulse contains contributions from all earlier impulses.
        amp=s+model.w["state_jump_beta"][-1]*feedback[t]
        feedback[t:]+=amp*h[:len(light)-t];direct[t:]+=s*h[:len(light)-t]
    if light.sum()<=1:near(feedback,direct,"single-pulse equivalence")
    m=L["memory"]
    return dict(blind=raw,own=m[ids,None]*feedback,swap=m[donors,None]*feedback,
                field=np.full((len(ids),1),L["field"])*feedback,direct=m[ids,None]*direct)


def rotation(eligible,ids):
    return eligible[(np.searchsorted(eligible,ids)-1)%len(eligible)]


def combine(parts,eta):
    return {m:parts["blind"] if m=="blind" else parts["blind"]+eta*x for m,x in parts.items()}


def run_field(f,model,eta=None,archive=None):
    y,u,tracks=(f[k] for k in ("y","light","track"))
    events=np.flatnonzero(u);reg=field_events(f,model)
    audit=Audit(archive) if archive is not None else None
    def ck(key,value):
        if audit is not None:audit.check(key,value)
    for k in ("time","light","track"):ck(k,f[k])
    ck("history_pulse_index",np.asarray(list(reg),int));ck("history_pulse_error",np.array(list(reg.values())))
    pairs=factual_pairs(events,len(u)-1);stats=[];counts=defaultdict(list);results=defaultdict(lambda:defaultdict(list))
    def tally(key,target,pred):
        for m,values in pred.items():
            e=values-target;err=e.astype(float)
            # Variance across cells at each single time, followed by a mean over physical minutes.
            results[key][m].append([np.mean(err**2),np.mean(err.mean(0)**2),
                                    np.mean(np.var(err,axis=0)),np.mean(np.var(target.astype(float),axis=0))])
        counts[key].append(len(target))
    for t,s,d in pairs:
        targets=(t,s);Ls=[prior(y,reg,q-d,targets) for q in targets]
        if any(L is None for L in Ls):continue
        shared=np.intersect1d(Ls[0]["used"],Ls[1]["used"])
        truth=(y[:,t:t+10]-y[:,t-1,None])-(y[:,s:s+10]-y[:,s-1,None])
        ids=shared[np.isfinite(truth[shared]).all(1)]
        if len(ids)<2:continue
        donors=rotation(shared,ids);assert np.all(donors!=ids)
        key="pair"+str(len(stats));pieces=[];factual=[]
        for k,val in (("target_index",t),("sham_index",s),("gap",d),("tracks",tracks[ids]),("truth",truth[ids])):
            ck(key+"_"+k,val)
        for name,q,L in zip(("event","sham"),targets,Ls):
            old=L["k"];lead=q-old
            assert events[events<q][-1]==q-d and not u[old:q].any() and not u[q+1:q+10].any()
            assert u[q]==int(name=="event")
            light=np.zeros(lead+10,int);on=light.copy();on[lead]=1
            arms=[forecasts(model,L,ids,donors,plan) for plan in (light,on)]
            for m in M:near(arms[0][m][:,:lead],arms[1][m][:,:lead],"identical pre-action state readout")
            arms=[{m:v[:,lead:] for m,v in part.items()} for part in arms]
            pieces.append({m:arms[1][m]-arms[0][m] for m in M})
            factual.append(arms[int(name=="event")])
            fields=dict(cut=old,past_index=L["events"],memory=L["memory"][ids],past_count=L["count"][ids],
                swap_track=tracks[donors],common_memory=np.full(len(ids),L["field"]),cut_hist=L["history"][ids],
                base=L["base"][ids],truth=y[ids,q:q+10],if_sham_blind=arms[0]["blind"],
                if_pulse_blind=arms[1]["blind"],if_sham_unit_own=arms[0]["own"],if_pulse_unit_own=arms[1]["own"])
            for k,v in fields.items():ck(key+"_"+name+"_"+k,v)
        ab={m:(pieces[0][m]+pieces[1][m])/2 for m in M};target=truth[ids];x=ab["own"];err=target-ab["blind"]
        stats.append([np.mean((x-x.mean(0))*(err-err.mean(0))),np.var(x,axis=0).mean()])
        if audit is None:continue
        pred=combine(ab,eta);near(pred["own"],pred["direct"],"single target methods coincide")
        for m,v in pred.items():ck(key+"_"+m,v)
        tally("paired/all",target,pred);tally("paired/gap_le48" if d<=48 else "paired/gap_gt48",target,pred)
        num=np.minimum(Ls[0]["count"][ids],Ls[1]["count"][ids])
        for n,sel in (("one",num==1),("at_least_two",num>=2)):
            if sel.sum()>=2:tally("paired/prior_"+n,target[sel],{m:v[sel] for m,v in pred.items()})
        for name,q,values in zip(("event","sham"),targets,factual):
            actual=y[ids,q:q+10];out=combine(values,eta)
            for m,p in out.items():ck(key+"_"+name+"_"+m,p)
            if name=="sham":
                for p in out.values():near(p,out["blind"],"no action")
            tally("factual/"+name,actual,out)
    if audit is None:return stats
    nroll=0
    for p in reg:
        L=prior(y,reg,p)
        if L is None or L["k"]+48>len(u):continue
        k=L["k"];target=y[:,k:k+48]-y[:,k-1,None]
        eligible=L["used"];ids=eligible[np.isfinite(target[eligible]).all(1)]
        if len(ids)<2:continue
        nroll+=1;donors=rotation(eligible,ids);light=u[k:k+48]
        pred=combine(forecasts(model,L,ids,donors,light),eta)
        pred={m:v-y[ids,k-1,None] for m,v in pred.items()}
        record=dict(past_index=L["events"],cut=k,tracks=tracks[ids],memory=L["memory"][ids],count=L["count"][ids],
                    swap_track=tracks[donors],common_memory=np.full(len(ids),L["field"]),
                    cut_hist=L["history"][ids],base=L["base"][ids],truth=target[ids],**pred)
        for name,v in record.items():ck(f"roll{p}_{name}",v)
        category=("none","one","two_or_more")[min(2,int(light.sum()))]
        tally("roll48/"+category,target[ids],pred);tally("roll48/all",target[ids],pred)
    audit.complete()
    coverage=dict(pulses=len(events),tracked_cells=len(y),eligible_history_pulses=len(reg),
                  proposed_pairs=len(pairs),scored_pairs=len(stats),complete_open48_windows=nroll)
    summary={}
    for label,methods in results.items():
        summary[label]={"windows":len(counts[label]),"cell_windows":sum(counts[label]),"scores":{}}
        for m,z in methods.items():
            mse,avg,center,null=np.mean(z,axis=0)
            summary[label]["scores"][m]=dict(rmse=float(np.sqrt(mse)),mean_curve_rmse=float(np.sqrt(avg)),
                between_cell_rmse=float(np.sqrt(center)),centered_mse=float(center),centered_null_mse=float(null),
                centered_r2=float(1-center/null) if null>0 else None)
    return coverage,summary


def compare(got,expected):
    assert set(got)==set(expected)
    for k,v in got.items():
        if isinstance(v,dict):compare(v,expected[k])
        elif v is None:assert expected[k] is None
        else:np.testing.assert_allclose(v,expected[k],rtol=3e-6,atol=2e-7,err_msg=k)


def main(a):
    summary=json.loads((a.run/"summary.json").read_text())
    assert sha(a.weights)==summary["weights_sha"] and sha(a.legacy/"panel.npz")==summary["training"]["source_sha"]
    assert sha(a.legacy/"complement-panel.npz")==summary["complement_source_sha"]
    external={p.stem:p for p in a.fields}
    assert len(external)==len(a.fields) and {k:sha(p) for k,p in external.items()}==summary["external_sha"]
    with np.load(a.weights,allow_pickle=False) as raw:model=Frozen(dict(raw))
    fields={};source=[];keys=("time","light","track","y")
    for view,file in ((1,"panel.npz"),(2,"complement-panel.npz")):
        with np.load(a.legacy/file,allow_pickle=False) as data:
            for rep in ([1,2,3,4,5] if view==1 else [4,5]):
                f={k:data[f"r{rep}_{k}"] for k in keys}
                if rep<=3:source.append(f)
                else:fields[f"binary_r{rep}_v{view}"]=f
    stats=np.array([np.mean(run_field(f,model),axis=0) for f in source]);assert stats.shape==(3,2)
    n,d=stats.mean(0);eta=float(np.clip(n/(1.1*d),0,1))
    with np.load(a.run/"gain.npz",allow_pickle=False) as g:
        near(g["train_repeats"],[1,2,3],"source repeat labels");near(g["observation_offsets"],[5,6,7,8],"completed response")
        near(g["half_life"],48,"decay");near(g["centered_train_moments"],stats,"source sufficient statistics")
        near(g["gain"],eta,"gain")
    near(summary["training"]["repeat_moments"],stats,"summary moments");near(summary["training"]["gain"],eta,"summary gain")
    near(summary["training"]["signed_unconstrained"],n/d,"unconstrained source slope")
    assert set(summary["test"])==set(fields)|set(external)
    results={}
    for key in summary["test"]:
        if key in fields:f=fields[key]
        else:
            with np.load(external[key],allow_pickle=False) as z:f={k:z[k] for k in keys}
        with np.load(a.run/(key+".npz"),allow_pickle=False) as archive:coverage,metrics=run_field(f,model,eta,archive)
        original=summary["test"][key].copy()
        assert coverage==original.pop("coverage");compare(metrics,original)
        results[key]=dict(coverage=coverage,metrics={k:v for k,v in metrics.items()
                          if k in ("paired/all","roll48/two_or_more","factual/sham")})
    report=dict(verified=True,summary_sha=sha(a.run/"summary.json"),audit_sha=sha(Path(__file__)),
                source_repeats=[1,2,3],source_view=1,source_moments=stats.tolist(),gain=eta,fields=results,
                scope="Source repeat IDs are archived; the original binary panel lacks acquisition dates. External field IDs refer to supplied input files. All eligible outcomes, pairing, causal histories, donor identities and archived arrays replayed; experimental access history was not observed.")
    (a.run/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","legacy","weights"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--fields",type=Path,nargs="*",default=[])
    main(p.parse_args())
