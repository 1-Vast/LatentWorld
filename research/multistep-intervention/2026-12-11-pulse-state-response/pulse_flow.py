"""A shared two-dimensional flow with light-triggered jumps for minute-resolved ERK trajectories."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


BITS=np.array(list("1011010011110000101"),int)
OFF=np.array([-1,-5,-11])
METHODS=("additive","state_jump","interval","fir","carry","r8")
KNOTS=np.array([0,2,4,6,9,14,20,30,45,65,90,120])


def kernel(t,ky,ka):
    return (np.exp(-ky*t)-np.exp(-ka*t))/(ka-ky)


def initial(w,history,b):
    ky,ka=w["rates"];g=history[:,0]-b
    # From t-5 to t-1 the group received no light. Invert this four-minute natural segment.
    drive=(g-np.exp(-4*ky)*(history[:,1]-b))/kernel(4.,ky,ka)
    return g,w["shrink"]*np.exp(-4*ka)*drive


def response(w,b,g,gap,method):
    features=[np.ones(len(b)),b-w["bref"]]
    if method=="state_jump":features.append(g)
    if method=="interval":features.append(np.exp(-gap/20))
    return np.column_stack(features)


def fir_features(x,b,light,gap):
    n,T=light.shape;t=np.arange(T)
    eye=np.eye(len(KNOTS))
    basis=np.stack([np.interp(t,KNOTS,col,right=0.) for col in eye],axis=1)
    impulses=np.zeros((n,T,len(KNOTS)));pairs=np.zeros_like(impulses)
    for j in np.flatnonzero(light.any(0)):
        on=np.flatnonzero(light[:,j])
        pulse_lag=np.minimum(gap[on]+j,1e5)
        if j:
            hist=light[on,:j]
            recent=np.max(np.where(hist,np.arange(j),-100000),axis=1)
            pulse_lag=np.minimum(pulse_lag,j-recent)
        impulses[on,j:] += basis[None,:T-j]
        pairs[on,j:] += np.exp(-pulse_lag/20)[:,None,None]*basis[None,:T-j]
    g=x[:,0]-b;d=x[:,0]-x[:,1];s=x[:,0]-x[:,2]
    shape=np.column_stack((np.ones(n),b,g,d,s,d*d,s*s))
    clock=np.column_stack((np.ones(T),np.exp(-(t+1)/6),np.exp(-(t+1)/25),np.exp(-(t+1)/70)))
    block=(shape[:,None,:,None]*clock[None,:,None,:]).reshape(n,T,-1)
    return np.concatenate((block,impulses,pairs,impulses*g[:,None,None],impulses*b[:,None,None],
                           impulses*s[:,None,None]),axis=2)


def predict(w,history,baseline,light,gap=np.inf,method="state_jump",*,return_state=False,initial_state=None):
    """history columns t-1,t-5,t-11; light at t..t+T-1; gap in minutes at t; returns N by T."""
    x=np.asarray(history,dtype=float);b=np.broadcast_to(np.asarray(baseline,float),(len(x),))
    action=np.asarray(light);action=np.broadcast_to(action,(len(x),action.shape[-1]))
    if x.shape!=(len(b),3) or not np.isin(action,[0,1]).all():raise ValueError("Invalid pulse or history layout")
    gap=np.broadcast_to(np.asarray(gap,float),(len(x),)).copy()
    if np.any(gap<=0):raise ValueError("Previous pulse must precede the origin")
    n,T=action.shape
    if method=="fir":
        return b[:,None]+(fir_features(x,b,action,gap)/w["fir_scale"])@w["fir_coef"]
    if method=="carry":return np.broadcast_to(x[:,:1],(n,T)).copy()
    if method=="r8":
        if action[:,np.arange(T)%10!=0].any():raise ValueError("R8 requires a ten-minute grid")
        y=np.full((n,T),np.nan);s=x.copy()
        for j in range(0,T,10):
            v,near,far=s.T;a=action[:,j];d=v-near;slow=v-far
            f=np.column_stack((v,a,d,slow,a*v,a*d,a*slow,d*d,slow*slow,d*slow,np.tanh(100*d*slow)))
            z=v[:,None]+(f-w["r8_mean"])/w["r8_scale"]@w["r8_weight"]+w["r8_bias"]
            if j+5<T:y[:,j+5]=z[:,1]
            if j+9<T:y[:,j+9]=z[:,0]
            s=np.column_stack((z,v))
        return y
    if method not in METHODS[:3]:raise ValueError(method)
    ky,ka=w["rates"]
    g,a=initial(w,x,b) if initial_state is None else np.asarray(initial_state,float).T.copy()
    y=np.empty((n,T));states=np.empty((n,T,2)) if return_state else None
    for j in range(T):
        g=np.exp(-ky)*g+kernel(1.,ky,ka)*a
        a=np.exp(-ka)*a
        on=action[:,j].astype(bool)
        if on.any():
            a[on]+=response(w,b[on],g[on],gap[on],method)@w[method+"_beta"]
            gap[on]=0.
        y[:,j]=b+g
        if return_state:states[:,j]=np.column_stack((g,a))
        gap+=1.
    return (y,states) if return_state else y


def windows(panel,reps,view,common=False):
    bits=BITS if view==1 else 1-BITS;padded=np.zeros(181,int);padded[::10]=bits
    groups=[]
    for rep in reps:
        t,y,l,ids=[panel[f"r{rep}_{k}"] for k in ("time","y","light","track")]
        np.testing.assert_array_equal(np.diff(t),np.ones(len(t)-1))
        origin,=[i for i in range(11,len(t)-190) if np.array_equal(l[i:i+181],padded)]
        assert not l[:origin].any()
        base=y[:,origin-11:origin].astype(float);b=np.full(len(y),np.nan)
        good=np.isfinite(base).sum(1)>=5;b[good]=np.nanmedian(base[good],axis=1)
        for slot in range(8 if common else 19):
            start=origin+10*slot;T=min(120,10*(19-slot))
            history=y[:,start+OFF].astype(float)
            use=np.flatnonzero(np.isfinite(b)&np.isfinite(history).all(1))
            if not len(use):continue
            past=np.flatnonzero(l[:start]);gap=float(start-past[-1]) if len(past) else np.inf
            group=dict(rep=rep,view=view,slot=slot,time=int(t[start]),track=ids[use],x=history[use],b=b[use],
                       gap=gap,act=l[start:start+T].astype(int),y=y[use,start:start+T].astype(float))
            if T>=40:group["obs"]=y[np.ix_(use,start+40+OFF)].astype(float)
            groups.append(group)
    return groups


def jump_fit(groups,rates,shrink):
    w=dict(rates=np.array(rates),shrink=np.array(shrink),bref=np.mean([np.mean(g["b"]) for g in groups]))
    ky,ka=rates;t=np.arange(10)
    for method in METHODS[:3]:
        xx=[];ww=[];yy=[]
        for z in groups:
            if not z["act"][0]:continue
            x,b=z["x"],z["b"];g,a=initial(w,x,b)
            natural=b[:,None]+np.exp(-ky*(t+1))*g[:,None]+kernel(t+1,ky,ka)*a[:,None]
            residual=z["y"][:,:10]-natural;k=kernel(t,ky,ka)
            mass=np.isfinite(residual)@(k*k);mask=mass>0
            num=np.nansum(residual*k,axis=1)
            jump=response(w,b,np.exp(-ky)*g+kernel(1.,ky,ka)*a,np.full(len(b),z["gap"]),method)
            xx.append(jump[mask]);ww.append(mass[mask]/mass[mask].sum());yy.append(num[mask]/mass[mask])
        X=np.vstack(xx);wt=np.concatenate(ww)/len(ww);Y=np.concatenate(yy)
        scale=np.sqrt(wt@(X*X));scale[scale<1e-8]=1.
        Z=X/scale;G=Z.T@(wt[:,None]*Z);reg=np.ones(len(scale))*.01;reg[0]=0.
        w[method+"_beta"]=np.linalg.solve(G+np.diag(reg),Z.T@(wt*Y))/scale
    return w


def fir_moments(groups):
    matrices=[];rhs=[]
    for g in groups:
        n,T=g["y"].shape;A=np.broadcast_to(g["act"],(n,T))
        F=fir_features(g["x"],g["b"],A,np.full(n,g["gap"]))
        Y=g["y"]-g["b"][:,None];ok=np.isfinite(Y)
        Z=F[ok];Y=Y[ok]
        if len(Y):
            matrices.append(Z.T@Z/len(Y));rhs.append(Z.T@Y/len(Y))
    return np.mean(matrices,axis=0),np.mean(rhs,axis=0)


def fir_fit(mom,lam):
    G,r=mom;s=np.sqrt(np.diag(G));s[s<1e-8]=1.
    reg=np.full(len(s),float(lam));reg[0]=0.
    return dict(fir_scale=s,fir_coef=np.linalg.solve(G/s[:,None]/s[None,:]+np.diag(reg),r/s))


def dev_loss(w,groups,method):
    vals=[]
    for g in groups:
        p=predict(w,g["x"],g["b"],g["act"][:80],g["gap"],method)
        vals.append(np.nanmean((p-g["y"][:,:80])**2))
    return float(np.sqrt(np.mean(vals)))


def freeze(panel,legacy):
    tr=windows(panel,(1,2),1);dev=windows(panel,(3,),1,True);full=windows(panel,(1,2,3),1)
    grid=[]
    for ty in (8,16,32):
        for ta in (2,4,8):
            if ta>=ty:continue
            for shrink in (0.,.5,1.):
                w=jump_fit(tr,(1/ty,1/ta),shrink)
                grid.append((dev_loss(w,dev,"additive"),ty,ta,shrink))
    _,ty,ta,rho=min(grid)
    w=jump_fit(full,(1/ty,1/ta),rho)
    m=fir_moments(tr)
    opts=[(dev_loss(fir_fit(m,k),dev,"fir"),k) for k in (.0001,.001,.01,.1)]
    w.update(fir_fit(fir_moments(full),min(opts)[1]))
    recipe=json.loads((legacy/"development.json").read_text())
    assert recipe["kept"]==[1,2,5,6,7,8] and digest(legacy/"panel.npz")==recipe["panel_sha256"]
    spec=importlib.util.spec_from_file_location("old_erk",legacy/"run.py");old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    step,_=old.train({r:old.make_fold(panel,r) for r in (1,2,3)},(1,2,3),set(recipe["kept"]))
    def closure(func):return dict(zip(func.__code__.co_freevars,(v.cell_contents for v in func.__closure__)))
    params=closure(closure(step)["fit"])
    for key in ("bias","mean","scale","weight"):w["r8_"+key]=params[key]
    w.update(fir_knots=KNOTS,history_offsets=OFF,minute_grid=np.array(1),interval_scale=np.array(20.))
    test=dev[0];p=predict(w,test["x"],test["b"],test["act"][:10],test["gap"],"r8")
    np.testing.assert_allclose(p[:,[9,5]],step(test["x"],np.full(len(p),test["act"][0]))[:,:2])
    return w,dict(flow_grid=grid,fir_grid=opts,tau_y=ty,tau_a=ta,initial_shrink=rho,fir_ridge=min(opts)[1])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cut_gap(g):
    prefix=np.flatnonzero(g["act"][:40])
    return float(40-prefix[-1]) if len(prefix) else g["gap"]+40


def score(truth,pred,groups,h):
    # Root of mean cell MSE, equally weighting slots, views and independent repeats.
    by={};all_slots=[]
    for z,idx in groups:
        y=truth[idx,:h];p=pred[idx,:h]
        valid=np.isfinite(y)&np.isfinite(p);count=valid.sum(0)
        mse=np.divide(np.where(valid,(y-p)**2,0.).sum(0),count,out=np.full(h,np.nan),where=count>0)
        by.setdefault((z["rep"],z["view"]),[]).append(mse);all_slots.append(mse)
    def root_mean(rows):
        a=np.asarray(rows);cnt=np.isfinite(a).sum(0)
        mean=np.divide(np.nansum(a,0),cnt,out=np.full(h,np.nan),where=cnt>0)
        return dict(rmse=float(np.sqrt(np.nanmean(mean))),minute_rmse=np.sqrt(mean).tolist())
    return dict(macro=root_mean(all_slots),by_group={f"r{r}_v{v}":root_mean(rows) for (r,v),rows in by.items()})


def pulse_gaps(groups,truth,pred):
    result={}
    for z,idx in groups:
        if not z["act"][40]:continue
        lag=cut_gap(z);key="first" if not np.isfinite(lag) else str(int(lag))
        a=truth[idx,40:50]-truth[idx,39,None];p=pred[idx,40:50]-pred[idx,39,None]
        mask=np.isfinite(a)&np.isfinite(p);n=mask.sum(0)
        if not n.any():continue
        def avg(x):return np.divide(np.where(mask,x,0.).sum(0),n,out=np.full(10,np.nan),where=n>0)
        result.setdefault(key,[]).append(dict(repeat=z["rep"],view=z["view"],slot=z["slot"]+4,
            actual=avg(a).tolist(),predicted=avg(p).tolist(),n=n.tolist()))
    return result


def branch_test(w,groups,store):
    matches=[]
    for repeat in (4,5):
        candidates=[g for g,_ in groups if g["rep"]==repeat]
        for on in candidates:
            for off in candidates:
                if not(on["act"][40] and not off["act"][40] and np.array_equal(on["act"][:40],off["act"][:40])):continue
                key=f"r{repeat}_v{on['view']}s{on['slot']}_v{off['view']}s{off['slot']}"
                arm_truth=[]
                for g in (on,off):
                    response_y=g["y"][:,40:]-g["y"][:,39,None]
                    arm_truth.append(np.nanmean(response_y,axis=0))
                    arm=f"{key}_v{g['view']}s{g['slot']}"
                    store[arm+"_observed_mean"]=arm_truth[-1]
                    store[arm+"_observed_n"]=np.isfinite(response_y).sum(0)
                diff=arm_truth[0]-arm_truth[1];store[key+"_truth"]=diff
                item=dict(id=key,on_clock=on["time"],off_clock=off["time"],
                          cut_level_difference=float(np.nanmean(on["y"][:,39])-np.nanmean(off["y"][:,39])),scores={})
                for method in METHODS:
                    profiles=[]
                    for g in (on,off):
                        arms=[]
                        for plan in (on,off):
                            p=predict(w,g["x"],g["b"],plan["act"],g["gap"],method);arms.append(p)
                            store[f"{key}_{method}_from_v{g['view']}s{g['slot']}_plan_v{plan['view']}s{plan['slot']}"]=p
                        np.testing.assert_allclose(arms[0][:,:40],arms[1][:,:40],equal_nan=True)
                        mask=np.isfinite(g["y"][:,40:])&np.isfinite(g["y"][:,39,None])
                        change=np.where(mask,arms[0][:,40:]-arms[1][:,40:],np.nan)
                        ok=np.isfinite(change).sum(0)
                        profiles.append(np.divide(np.nansum(change,0),ok,out=np.full(80,np.nan),where=ok>0))
                    model=(profiles[0]+profiles[1])/2;store[key+"_"+method]=model
                    item["scores"][method]={str(n):float(np.sqrt(np.nanmean((model[:n]-diff[:n])**2)))
                                             for n in (10,40,80)}
                matches.append(item)
    assert len(matches)==4
    return matches


def safe(value):
    if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):return None
    return value


def main(args):
    with np.load(args.legacy/"panel.npz",allow_pickle=False) as old:
        w,dev=freeze(old,args.legacy)
        groups=windows(old,(4,5),1,True)
    with np.load(args.legacy/"complement-panel.npz",allow_pickle=False) as new:
        groups.extend(windows(new,(4,5),2,True))
    chunks=[];start=0
    for g in groups:
        ix=np.arange(start,start+len(g["x"]));chunks.append((g,ix));start+=len(ix)
    assert len(chunks)==32
    store={key:np.concatenate([g[key] for g in groups]) for key in ("track","x","b","y","obs")}
    for key in ("rep","view","time","slot","gap"):
        store[key]=np.concatenate([np.full(len(g["x"]),g[key]) for g in groups])
    store["light"]=np.vstack([np.tile(g["act"],(len(g["x"]),1)) for g in groups])
    report=dict(development=dev,hashes={k:digest(args.legacy/k) for k in
                ("panel.npz","complement-panel.npz","run.py","development.json")},scores={},gap_response={})
    for method in METHODS:
        paths=[];restarts=[];states=[];swaps=[]
        for g in groups:
            out=predict(w,g["x"],g["b"],g["act"],g["gap"],method,return_state=method in METHODS[:3])
            if method in METHODS[:3]:
                out,state=out;states.append(state)
                source=np.column_stack(initial(w,g["x"],g["b"]))
                mid=state[:,39]
                def resume(s):
                    return predict(w,g["x"],g["b"],g["act"][40:],cut_gap(g),method,initial_state=s)
                np.testing.assert_allclose(resume(mid),out[:,40:],rtol=1e-10,atol=1e-12)
                swapped=source+np.roll(mid-source,1,axis=0)
                swaps.append(np.column_stack((out[:,:40],resume(swapped))))
            opened=out.copy();ok=np.isfinite(g["obs"]).all(1);opened[:,40:]=np.nan
            if ok.any():opened[ok,40:]=predict(w,g["obs"][ok],g["b"][ok],g["act"][40:],cut_gap(g),method)
            paths.append(out);restarts.append(opened)
        pred=np.vstack(paths);updated=np.vstack(restarts)
        store[method]=pred;store[method+"_observed"]=updated
        if states:store[method+"_states"]=np.concatenate(states)
        report["gap_response"][method]=pulse_gaps(chunks,store["y"],pred)
        for name,values in ((method,pred),(method+"_observed",updated)):
            report["scores"][name]={str(h):score(store["y"],values,chunks,h) for h in (80,120)}
            # Direct comparison to native R8 coordinates, on every slot at +5 and +9.
            selected=np.isin(np.arange(120)%10,[5,9])
            report["scores"][name]["r8_coordinates"]=score(store["y"][:,selected],values[:,selected],chunks,24)
            report["scores"][name]["r8_coordinates_h8"]=score(store["y"][:,selected],values[:,selected],chunks,16)
        good=np.isfinite(store["obs"]).all(1)
        obs_truth=np.where(good[:,None],store["y"][:,40:],np.nan)
        report["scores"][method]["suffix_obs_matched"]=score(obs_truth,pred[:,40:],chunks,80)
        report["scores"][method+"_observed"]["suffix_obs_matched"]=score(obs_truth,updated[:,40:],chunks,80)
        if swaps:
            z=np.vstack(swaps);store[method+"_swap_delta"]=z
            report["scores"][method+"_swap_delta"]={"suffix":score(store["y"][:,40:],z[:,40:],chunks,80)}
    erase={**w,"state_jump_beta":w["state_jump_beta"].copy()};erase["state_jump_beta"][-1]=0.
    erased=np.vstack([predict(erase,g["x"],g["b"],g["act"],g["gap"],"state_jump") for g in groups])
    store["state_jump_erased"]=erased
    report["scores"]["state_jump_erased"]={str(h):score(store["y"],erased,chunks,h) for h in (80,120)}
    branch={};report["branches"]=branch_test(w,chunks,branch)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in (("heldout",store),("weights",w),("branches",branch)):
        np.savez_compressed(args.out/(name+".npz"),**data)
    (args.out/"summary.json").write_text(json.dumps(safe(report),indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("legacy","out"):p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
