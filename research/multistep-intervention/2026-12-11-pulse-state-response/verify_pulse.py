"""Replay frozen ERK predictions. Requires NumPy and completed output archives; performs no fit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PHYSICAL = ("additive","state_jump","interval")
TRANSFER = ("carry",*PHYSICAL,"fir")
ALL = (*TRANSFER,"r8")
LAGS = np.array([1,5,11])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def near(x,y,name):
    np.testing.assert_allclose(np.asarray(x,dtype=float), np.asarray(y,dtype=float),
                               rtol=3e-8,atol=3e-10,equal_nan=True,err_msg=name)


def mean(x,axis=0):
    x=np.asarray(x,dtype=float)
    n=np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


class Audit:
    def __init__(self,archive):
        self.archive=archive
        self.used=set()

    def check(self,key,value):
        self.used.add(key)
        actual=self.archive[key]
        if np.asarray(value).dtype.kind in "USbiu":
            np.testing.assert_array_equal(actual,value,err_msg=key)
        else:
            near(actual,value,key)

    def complete(self):
        require(self.used==set(self.archive.files),f"unexpected archive keys {set(self.archive.files)-self.used}")


class Frozen:
    def __init__(self,w):
        self.w=w
        ky,ka=w["rates"]
        require(0<ky<ka,"ordered decay rates")
        eig,U=np.linalg.eig(np.array([[-ky,1.],[0.,-ka]]))
        self.F=(U*np.exp(eig))@np.linalg.inv(U)
        self.F4=np.linalg.matrix_power(self.F,4)
        np.testing.assert_array_equal(w["history_offsets"],-LAGS)
        near([w["minute_grid"],w["interval_scale"]],[1,20],"fixed time units")

    def start(self,x,b):
        g=x[:,0]-b
        drive=(g-self.F4[0,0]*(x[:,1]-b))/self.F4[0,1]
        return np.column_stack((g,self.w["shrink"]*self.F4[1,1]*drive))

    def run(self,method,x,b,light,gap,state=None):
        x,b=np.asarray(x,float),np.asarray(b,float)
        w=self.w
        n,T=len(x),len(light)
        if method=="carry":
            return np.repeat(x[:,:1],T,axis=1),None
        if method=="fir":
            # Contract learned coefficients with the knot functions before summing pulses.
            c=w["fir_coef"]/w["fir_scale"]
            knots=w["fir_knots"]
            np.testing.assert_array_equal(knots,[0,2,4,6,9,14,20,30,45,65,90,120])
            t=np.arange(T)
            g,d,s=x[:,0]-b,x[:,0]-x[:,1],x[:,0]-x[:,2]
            shape=np.column_stack((np.ones(n),b,g,d,s,d*d,s*s))
            clock=np.vstack((np.ones(T),*(np.exp(-(t+1)/k) for k in (6.,25.,70.))))
            result=b[:,None]+shape@c[:28].reshape(7,4)@clock
            curves=np.stack([np.interp(t,knots,v,right=0.) for v in c[28:].reshape(5,len(knots))])
            previous=-float(gap)
            for i in np.flatnonzero(light):
                factors=np.column_stack((np.ones(n),np.full(n,np.exp(-(i-previous)/20.)),g,b,s))
                result[:,i:] += factors@curves[:,:T-i]
                previous=i
            return result,None
        if method=="r8":
            require(not np.any(light[np.arange(T)%10!=0]),"R8 requires aligned pulse opportunities")
            values=np.full((n,T),np.nan)
            v,p,q=x.T
            for i in range(0,T,10):
                d,s=v-p,v-q
                a=np.full(n,light[i])
                f=np.stack((v,a,d,s,a*v,a*d,a*s,d*d,s*s,d*s,np.tanh(100*d*s)),axis=1)
                z=v[:,None]+(f-w["r8_mean"])/w["r8_scale"]@w["r8_weight"]+w["r8_bias"]
                if i+5<T: values[:,i+5]=z[:,1]
                if i+9<T: values[:,i+9]=z[:,0]
                v,p,q=z[:,0],z[:,1],v
            return values,None
        base="state_jump" if method=="state_jump_erased" else method
        require(base in PHYSICAL,method)
        beta=w[base+"_beta"]
        z=self.start(x,b) if state is None else state.copy()
        states=np.empty((n,T,2))
        previous=-float(gap)
        for i,on in enumerate(light):
            z=z@self.F.T
            if on:
                kick=beta[0]+beta[1]*(b-w["bref"])
                if method=="state_jump": kick=kick+beta[2]*z[:,0]
                if method=="interval": kick=kick+beta[2]*np.exp(-(i-previous)/20.)
                z[:,1]+=kick
                previous=i
            states[:,i]=z
        return b[:,None]+states[:,:,0],states


def verify_core(root,model):
    report=json.loads((root/"summary.json").read_text())
    with np.load(root/"heldout.npz",allow_pickle=False) as store:
        d={k:store[k] for k in ("rep","view","slot","time","track","x","b","y","obs","gap","light")}
        groups={}
        for rep in (4,5):
            for view in (1,2):
                origin=None
                for slot in range(8):
                    rows=np.flatnonzero((d["rep"]==rep)&(d["view"]==view)&(d["slot"]==slot))
                    require(len(rows)>0 and len(set(d["track"][rows]))==len(rows),"held-out unit identities")
                    i=rows[0]
                    bits=np.array(list("1011010011110000101"),int)
                    if view==2: bits=1-bits
                    light=np.zeros(120,int)
                    light[::10]=bits[slot:slot+12]
                    past=np.flatnonzero(bits[:slot])
                    gap=10*(slot-past[-1]) if len(past) else np.inf
                    if origin is None: origin=d["time"][i]
                    near(d["gap"][rows],gap,"physical prior pulse")
                    near(d["time"][rows],origin+10*slot,"physical slot")
                    near(d["light"][rows],np.broadcast_to(light,(len(rows),120)),"minute alignment")
                    near(d["obs"][rows],d["y"][rows][:,40-LAGS],"causal cut observations")
                    groups[rep,view,slot]=(rows,light,gap)
        ix=np.concatenate([v[0] for v in groups.values()])
        require(len(set(ix))==len(ix)==len(d["y"]),"held-out row accounting")
        def check_score(rows,expected):
            # rows are per-minute MSEs, with the cell mean already taken within each slot.
            def record(curves,entry):
                curve=np.sqrt(mean(curves))
                near(entry["minute_rmse"],curve,"per-minute score")
                near(entry["rmse"],np.sqrt(mean(curve**2,axis=None)),"curve score")
            record(list(rows.values()),expected["macro"])
            for r in (4,5):
                for v in (1,2):
                    record([a for (re,vi,_),a in rows.items() if (re,vi)==(r,v)],expected["by_group"][f"r{r}_v{v}"])
        scores=0
        for method in (*ALL,"state_jump_erased"):
            paths={method:store[method]}
            if method!="state_jump_erased":paths[method+"_observed"]=store[method+"_observed"]
            if method in PHYSICAL:
                paths[method+"_swap_delta"]=store[method+"_swap_delta"]
                latent=store[method+"_states"]
            gap_records={}
            errors={key:{} for key in paths}
            for key,(ids,act,gap) in groups.items():
                x,b,y=d["x"][ids],d["b"][ids],d["y"][ids]
                pred,z=model.run(method,x,b,act,gap)
                near(paths[method][ids],pred,method)
                before=np.flatnonzero(act[:40])
                lag=40-before[-1] if len(before) else gap+40
                obs=d["obs"][ids];ok=np.isfinite(obs).all(1)
                if method!="state_jump_erased":
                    updated=pred.copy();updated[:,40:]=np.nan
                    if ok.any():updated[ok,40:]=model.run(method,obs[ok],b[ok],act[40:],lag)[0]
                    near(paths[method+"_observed"][ids],updated,method+" observation")
                if method in PHYSICAL:
                    near(latent[ids],z,"full hidden trajectory")
                    near(model.run(method,x,b,act[40:],lag,z[:,39])[0],pred[:,40:],"cut composition")
                    start=model.start(x,b)
                    swap=start+np.roll(z[:,39]-start,1,axis=0)
                    near(paths[method+"_swap_delta"][ids],np.column_stack((pred[:,:40],model.run(method,x,b,act[40:],lag,swap)[0])),"swap")
                for label,values in paths.items():
                    e=(values[ids]-y)**2
                    err={"80":mean(e[:,:80]),"120":mean(e)}
                    if label.endswith("_swap_delta"):
                        err={"suffix":mean(e[:,40:])}
                    elif method!="state_jump_erased":
                        narrow=mean(e[:,np.isin(np.arange(120)%10,[5,9])])
                        err.update(r8_coordinates=narrow,r8_coordinates_h8=narrow[:16],suffix_obs_matched=mean(np.where(ok[:,None],e[:,40:],np.nan)))
                    for tag,v in err.items():errors[label].setdefault(tag,{})[key]=v
                if method!="state_jump_erased" and act[40]:
                    a=y[:,40:50]-y[:,39,None];v=pred[:,40:50]-pred[:,39,None]
                    mask=np.isfinite(a)&np.isfinite(v)
                    if mask.any():gap_records[key]=(str(int(lag)) if np.isfinite(lag) else "first",mean(np.where(mask,a,np.nan)),mean(np.where(mask,v,np.nan)),mask.sum(0))
            for label,sections in errors.items():
                require(set(sections)==set(report["scores"][label]),"score coverage "+label)
                for tag,rows in sections.items():
                    check_score(rows,report["scores"][label][tag]);scores+=1
            if method!="state_jump_erased":
                seen=set()
                for lag,records in report["gap_response"][method].items():
                    for item in records:
                        key=item["repeat"],item["view"],item["slot"]-4
                        lag0,a,v,n=gap_records[key]
                        require(lag==lag0 and key not in seen,"gap cell membership")
                        seen.add(key);near(item["actual"],a,"gap truth");near(item["predicted"],v,"gap pred");near(item["n"],n,"gap n")
                require(seen==set(gap_records),"gap coverage")
    branches=core_branches(root,model,d,groups,report["branches"])
    return {"rows":len(ix),"repeat_ids":[4,5],"views_per_repeat":2,"windows":len(groups),
            "scores":scores,"matched_branches":branches}


def core_branches(root,model,d,groups,report):
    records={r["id"]:r for r in report}
    seen=set()
    with np.load(root/"branches.npz",allow_pickle=False) as f:
        bank=Audit(f)
        for left,(ii,on,_) in groups.items():
            for right,(jj,off,_) in groups.items():
                if left[0]!=right[0] or not on[40] or off[40] or not np.array_equal(on[:40],off[:40]): continue
                key=f"r{left[0]}_v{left[1]}s{left[2]}_v{right[1]}s{right[2]}"
                seen.add(key); rec=records[key]
                near([rec["on_clock"],rec["off_clock"]],[d["time"][ii[0]],d["time"][jj[0]]],"arm origin clocks")
                near(rec["cut_level_difference"],mean(d["y"][ii,39])-mean(d["y"][jj,39]),"different observed cut levels")
                truth=[]
                for arm,ids in ((left,ii),(right,jj)):
                    label=f"{key}_v{arm[1]}s{arm[2]}"
                    delta=d["y"][ids,40:]-d["y"][ids,39,None]
                    truth.append(mean(delta))
                    bank.check(label+"_observed_mean",truth[-1]);bank.check(label+"_observed_n",np.isfinite(delta).sum(0))
                diff=truth[0]-truth[1]
                bank.check(key+"_truth",diff)
                for method in ALL:
                    deltas=[]
                    for src,ids in ((left,ii),(right,jj)):
                        pred=[]
                        for target,act in ((left,on),(right,off)):
                            v=model.run(method,d["x"][ids],d["b"][ids],act,groups[src][2])[0]
                            bank.check(f"{key}_{method}_from_v{src[1]}s{src[2]}_plan_v{target[1]}s{target[2]}",v)
                            pred.append(v)
                        near(pred[0][:,:40],pred[1][:,:40],"same pre-branch response")
                        ok=np.isfinite(d["y"][ids,39,None])&np.isfinite(d["y"][ids,40:])
                        deltas.append(mean(np.where(ok,pred[0][:,40:]-pred[1][:,40:],np.nan)))
                    effect=(deltas[0]+deltas[1])/2
                    bank.check(key+"_"+method,effect)
                    for n in (10,40,80):
                        near(rec["scores"][method][str(n)],np.sqrt(mean((effect[:n]-diff[:n])**2,axis=None)),"contrast score")
        bank.complete()
    require(len(seen)==4 and seen==set(records),"all four factual contrasts")
    return len(seen)


def median(y):
    out=np.full(len(y),np.nan); ok=np.isfinite(y).sum(1)>=5
    if ok.any(): out[ok]=np.nanmedian(y[ok],axis=1)
    return out


def external_open(model,field,root,name,ref):
    y,act,tracks=field["y"],field["light"],field["track"]
    events=np.flatnonzero(act)
    fixed=median(y[:,max(0,events[0]-11):events[0]])
    groups={}
    with np.load(root/(name+"_open.npz"),allow_pickle=False) as f:
        bank=Audit(f)
        for t in range(events[0],events[-1]-118,40):
            if t<11 or t+119>events[-1]: continue
            hist=y[:,t-LAGS]; actual=y[:,t:t+120]; light=act[t:t+120]
            gap=t-events[events<t][-1] if (events<t).any() else np.inf
            local=median(y[:,t-11:t])
            common=np.isfinite(actual).all(1)&np.isfinite(hist).all(1)
            for policy,b in (("fixed",fixed),("local",local),("local_matched_fixed",local),("fixed_matched_local",fixed)):
                good=common&np.isfinite(b)
                if "matched" in policy:good&=np.isfinite(fixed)&np.isfinite(local)
                if not good.any():continue
                key=f"{policy}_{t}_"
                for suffix,v in (("track",tracks[good]),("truth",actual[good]),("state_inputs",hist[good]),
                                 ("baseline",b[good]),("gap",gap),("actions",light)):
                    bank.check(key+suffix,v)
                windows,units,curves=groups.setdefault(policy,([],set(),{m:[] for m in TRANSFER}))
                windows.append(int(sum(good))); units.update(tracks[good].tolist())
                for m in TRANSFER:
                    v=model.run(m,hist[good],b[good],light,gap)[0]
                    bank.check(key+m,v)
                    curves[m].append(np.mean((v-actual[good])**2,axis=0))
        bank.complete()
    require(set(groups)==set(ref),"external open policy support")
    for policy,(windows,units,curves) in groups.items():
        record=ref[policy]
        near([record["windows"],record["cell_windows"],record["distinct_tracks"]],[len(windows),sum(windows),len(units)],"open support")
        require(set(record["scores"])==set(TRANSFER),"open model coverage")
        for m,rows in curves.items():
            mse=np.mean(rows,axis=0)
            for n in (80,120):
                score=record["scores"][m][str(n)]
                near([score["curve_rmse"],score["last10_rmse"]],
                     [np.sqrt(mse[:n].mean()),np.sqrt(mse[n-10:n].mean())],"external open score")
    return {k:len(v[0]) for k,v in groups.items()}


def factual_pairs(events,last):
    """Select as-yet-unused no-light times with the same last pulse age as the event."""
    used=set(); pairs=[]
    for index in range(2,len(events)):
        t=int(events[index]); age=int(t-events[index-1])
        if t<11 or t+9>last or ((events>t)&(events<=t+9)).any(): continue
        ranked=[]
        for j in range(1,len(events)-1):
            s=int(events[j])+age
            if s<11 or s in used or abs(s-t)>240 or events[j+1]<=s+9:continue
            anomaly=abs((events[index-1]-events[index-2])-(events[j]-events[j-1]))
            ranked.append((anomaly,abs(t-s),s))
        if ranked:
            s=min(ranked)[2]
            pairs.append((t,s,age));used.add(s)
    return pairs


def external_branches(model,field,root,name,ref):
    y,act,tracks,clock=(field[k] for k in ("y","light","track","time"))
    pulses=np.flatnonzero(act)
    fixed=median(y[:,max(0,pulses[0]-11):pulses[0]])
    pairs=factual_pairs(pulses,len(act)-1)
    require(len(pairs)==len(ref["proposed_pairs"]),"proposed pair count")
    on=np.zeros(10,int);on[0]=1;off=np.zeros(10,int)
    regs={}
    with np.load(root/(name+"_branches.npz"),allow_pickle=False) as f:
        bank=Audit(f)
        for index,(t,s,age) in enumerate(pairs):
            require(np.array_equal(act[t:t+10],on) and np.array_equal(act[s:s+10],off),"real observed plans")
            near([t-pulses[pulses<t][-1],s-pulses[pulses<s][-1]],age,"same elapsed time")
            rec=ref["proposed_pairs"][index]
            near([rec["pair_id"],rec["t"],rec["sham"],rec["gap"]],[index,clock[t],clock[s],age],"original pair assignment")
            disjoint=all(set(range(q-11,q)).isdisjoint(range(other,other+10)) for q,other in ((t,s),(s,t)))
            require(rec["history_disjoint_from_opposite_target"]==disjoint,"opposite target intersects history")
            if not disjoint:
                require(rec["shared_complete_tracks"] is None,"excluded pair must be removed before measurement reads")
                continue
            ht,hs=y[:,t-LAGS],y[:,s-LAGS];yt,ys=y[:,t:t+10],y[:,s:s+10]
            have=np.isfinite(np.column_stack((ht,hs,yt,ys))).all(1)
            near([rec["t"],rec["sham"],rec["gap"],rec["shared_complete_tracks"]],
                 [clock[t],clock[s],age,have.sum()],"pair aligned to actual field clock")
            for policy,b1,b2 in (("fixed",fixed,fixed),("local",median(y[:,t-11:t]),median(y[:,s-11:s]))):
                take=have&np.isfinite(b1)&np.isfinite(b2)
                if not take.any():continue
                k=f"{policy}_{index}_"
                observed=(yt[take]-ht[take,:1])-(ys[take]-hs[take,:1])
                trend=(ht[take,:1]-ht[take,1:])-(hs[take,:1]-hs[take,1:])
                for key,value in (("event",[clock[t],clock[s],age]),("track",tracks[take]),("event_hist",ht[take]),
                    ("sham_hist",hs[take]),("event_truth",yt[take]),("sham_truth",ys[take]),
                    ("event_base",b1[take]),("sham_base",b2[take]),("truth",observed),("pretrend",trend)):
                    bank.check(k+key,value)
                record=regs.setdefault(policy,{"n":[],"age":[],"obs":[],"trend":[],**{m:[] for m in TRANSFER}})
                record["n"].append(int(sum(take)));record["age"].append(age)
                record["obs"].append(np.mean(observed,axis=0));record["trend"].append(np.mean(trend,axis=0))
                for method in TRANSFER:
                    deltas=[]
                    for x,b in ((ht,b1),(hs,b2)):
                        pulse=model.run(method,x[take],b[take],on,age)[0]
                        sham=model.run(method,x[take],b[take],off,age)[0]
                        deltas.append(pulse-sham)
                    pred=(deltas[0]+deltas[1])/2
                    bank.check(k+method,pred)
                    record[method].append(np.mean(pred,axis=0))
        bank.complete()
    require(ref["cross_target_excluded"]==sum(not r["history_disjoint_from_opposite_target"] for r in ref["proposed_pairs"]),
            "number of pairs excluded by time alone")
    require(set(ref["evaluated"])==set(regs),"external factual pair policy support")
    for policy,data in regs.items():
        rec=ref["evaluated"][policy]
        near([rec["pairs"],rec["cell_pairs"]],[len(data["n"]),sum(data["n"])],"pair coverage")
        near(rec["gap_range"],[min(data["age"]),max(data["age"])],"lag range")
        observed=np.stack(data["obs"]);pre=np.stack(data["trend"])
        near(rec["observed_curve"],observed.mean(0),"field-arm truth")
        near(rec["mean_pretrend_4_and_10_min"],pre.mean(0),"mean pretrend")
        near(rec["rms_pair_pretrend_4_and_10_min"],np.sqrt(np.mean(pre**2,axis=0)),"RMS pretrend")
        require(set(rec["scores"])==set(TRANSFER),"branch method coverage")
        for method in TRANSFER:
            a=np.stack(data[method]); e=a-observed
            scores=rec["scores"][method]
            near(scores["mean_curve"],a.mean(0),"model mean curve")
            near([scores["pair_curve_rmse"],scores["mean_curve_rmse"],scores["centered_pair_rmse"]],
                 [np.sqrt(np.mean(e**2)),np.sqrt(np.mean(e.mean(0)**2)),np.sqrt(np.mean((e-e.mean(0))**2))],
                 "external pair macro scores")
    return {k:len(v["n"]) for k,v in regs.items()}


def save(folder,report):
    (folder/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


def main(args):
    require(bool(args.external)==bool(args.fields),"--external and --fields must be supplied together")
    weights=args.binary/"weights.npz"
    with np.load(weights,allow_pickle=False) as f:model=Frozen({k:f[k] for k in f.files})
    core=verify_core(args.binary,model)
    save(args.binary,{"verified":True,"weights_sha256":sha(weights),**core,
                      "scope":"Frozen predictions and scores checked against heldout.npz. Source fit was not rerun. "
                              "Matched contrasts involve different fields and times; same-cell unobserved branches are predictions."})
    if args.external:
        report=json.loads((args.external/"summary.json").read_text())
        require(sha(weights)==report["weights_sha"],"external weights do not match binary weights")
        inputs={p.stem:p for p in args.fields}
        require(len(inputs)==len(args.fields) and set(inputs)==set(report["fields"]),"supply all unique source fields in the external manifest")
        fields={}
        for name,path in sorted(inputs.items()):
            ref=report["fields"][name]
            digest=sha(path)
            require(ref["input_sha"]==digest,"source field SHA "+name)
            with np.load(path,allow_pickle=False) as f:field={k:f[k] for k in ("y","light","time","track")}
            n,T=field["y"].shape
            require(len(field["track"])==len(set(field["track"]))==n and len(field["time"])==len(field["light"])==T,"field dimensions")
            require(np.all(np.diff(field["time"])==1) and np.isin(field["light"],(0,1)).all(),"minute and input alignment")
            near([ref["tracks"],ref["pulses"]],[n,field["light"].sum()],"field manifest")
            fields[name]={"sha256":digest,"open_windows":external_open(model,field,args.external,name,ref["open"]),
                          "factual_pairs":external_branches(model,field,args.external,name,ref["branch"])}
            print("verified field",name,flush=True)
        save(args.external,{"verified":True,"weights_sha256":report["weights_sha"],"fields":fields,
                           "scope":"All supplied processed field archives replayed; preparation of those archives from microscopy "
                                   "was not independently repeated. Factual pulse and sham occur at different times in the same tracks; "
                                   "the same-latent pulse-minus-sham is a model contrast."})
    print("verified frozen replay",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--external",type=Path)
    p.add_argument("--fields",type=Path,nargs="+")
    main(p.parse_args())

