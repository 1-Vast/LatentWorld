"""Independently reconstruct the Cuomo time panel and replay selection and frozen predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def macro(pred, truth, groups):
    err = np.sqrt(np.mean((pred - truth)**2, axis=1))
    by = {str(g): float(err[groups == g].mean()) for g in np.unique(groups)}
    return by, float(np.mean(list(by.values())))


def audit_panel(raw, panel):
    parts = {}
    for prefix in ("cu", "je"):
        x = raw[prefix+"_mean"]
        if prefix == "cu":
            valid = (raw["cu_cells"] >= 10).all(1) & np.isfinite(x).all((1, 2))
            gr, donors = raw["cu_experiment"], raw["cu_donor"]
            train = valid & (raw["cu_split"] == "train")
            test = valid & (raw["cu_split"] == "test")
            dev_groups = sorted(set(gr[train]),key=lambda s: hashlib.sha256(s.encode()).digest())[:3]
            dev = train & np.isin(gr,dev_groups)
        else:
            valid = (raw["je_counts"] >= 10).all(1) & np.isfinite(x).all((1, 2))
            gr = raw["je_donor"]
            donors = np.array([v.split("-")[1].split("_")[0] for v in gr])
            test = valid & (raw["je_unit"] == "pool1")
            train = valid & (raw["je_unit"] == "pool10") & ~np.isin(gr, gr[test])
            dev = train & np.array([hashlib.sha256(k.encode()).digest()[0] < 52 for k in gr])
        ix = np.flatnonzero(train | test)
        roles = np.where(test[ix],"test",np.where(dev[ix],"dev","train"))
        parts[prefix] = (roles, donors[ix], gr[ix], ix)
    test_ids = set.union(*(set(d[r=="test"]) for r,d,g,i in parts.values()))
    dev_ids = set.union(*(set(d[r=="dev"]) for r,d,g,i in parts.values())) - test_ids
    for r,d,_,_ in parts.values():
        r[(r=="train") & np.isin(d,list(test_ids|dev_ids))] = "omit"
        r[(r=="dev") & np.isin(d,list(test_ids))] = "omit"
    r,d,g,ix = parts["cu"]
    for key,v in (("split",r),("group",g),("donor",d),("rows",ix)):
        np.testing.assert_array_equal(v,panel["Cuomo_"+key])
    sets = [set(d[r==s]) for s in ("train","dev","test")]
    assert all(not a & b for i,a in enumerate(sets) for b in sets[i+1:])
    gs = [set(g[r==s]) for s in ("train","dev","test")]
    assert all(not a & b for i,a in enumerate(gs) for b in gs[i+1:])
    x = raw["cu_mean"][ix]
    x = ((x-x.mean(axis=-1,keepdims=True))/np.maximum(x.std(axis=-1,keepdims=True),1e-8)).astype("float32")
    np.testing.assert_array_equal(x,panel["Cuomo_x"])
    np.testing.assert_array_equal(panel["Cuomo_hours"],[24.,24.,24.])
    assert [len(gs[k]) for k in range(3)]==[8,3,3]
    return x.astype(float),r,g


def queries(x, roles, group, role):
    h = x[roles==role]
    src,mid,y = [np.vstack((h[:,s],h[:,s+1])) for s in range(3)]
    return src,mid,y,np.tile(group[roles==role],2),np.repeat([0,1],len(h))


def official_time(x,tr):
    centers = tr.mean(0)
    flat = tr.reshape(-1,tr.shape[-1])
    scale = np.maximum(flat.std(0),.05)
    noise = np.mean(((tr-centers)/scale)**2,axis=2)
    diameter = np.mean(((centers[-1]-centers[0])/scale)**2)
    temp = max(.01,.025*diameter,.25*np.median(noise))
    logp = -np.mean(((x[:,None]-centers[None,:2])/scale)**2,axis=2)/(2*temp)
    prob=np.exp(logp-logp.max(1,keepdims=True))
    return prob/prob.sum(1,keepdims=True)


def historical(x, tr, groups):
    prob = official_time(x,tr)
    ids,counts = np.unique(groups,return_inverse=True,return_counts=True)[1:]
    w = 1./counts[ids]
    ref = np.einsum("i,ijk->jk",w/w.sum(),tr)
    z = tr-ref

    def reg(a,b,ww):
        p = a*np.sqrt(ww[:,None]/ww.sum())
        v = b*np.sqrt(ww[:,None]/ww.sum())
        # Dual form of the pre-existing ridge with trace-scaled penalty.
        gram = p @ p.T
        return p.T @ np.linalg.solve(gram+np.eye(len(p))*max(1e-12,np.trace(gram)),v)

    def maps(h):
        a,b=z[:,:-h],z[:,h:]
        n_step=a.shape[1]
        pooled=reg(a.reshape(-1,tr.shape[-1]),b.reshape(-1,tr.shape[-1]),np.repeat(w,n_step))
        individual=[reg(a[:,j],b[:,j],w) for j in range(n_step)]
        return pooled,np.stack(individual)

    one,local1=maps(1)
    two,local2=maps(2)
    z0 = x[:,None]-ref[:2]
    result=[]
    for keep in (0.,.25,.5,.75,1.):
        for local in (0.,.5,1.):
            if keep==1 and local!=0: continue
            s1 = keep*np.eye(tr.shape[-1])+(1-keep)*(local*local1+(1-local)*one)
            s2 = keep*np.eye(tr.shape[-1])+(1-keep)*(local*local2+(1-local)*two)
            mid = np.einsum("nsg,sgk->nsk",z0,s1[:2])
            path = np.einsum("nsg,sgk->nsk",mid,s1[1:])+ref[2:]
            direct = np.einsum("nsg,sgk->nsk",z0,s2)+ref[2:]
            result.append(tuple(np.einsum("ns,nsg->ng",prob,a) for a in (path,direct)))
    return result

GRID = [("tail",.85),("phase",True),("clock_cov",.7),("carry",.86),("local",.7),
        ("shared_horizon",.45),("rank",15),("decode_gain",.7),("radius",.7),("predictive",.6)]
BASE = dict(rank=6,tail=0.,phase=False,clock_cov=0.,carry=.45,local=.15,
            shared_horizon=0.,decode_gain=0.,radius=0.,predictive=0.)


def independent_fit(hist,groups,cfg):
    counted=np.unique(groups, return_inverse=True, return_counts=True)
    weight=1./counted[2][counted[1]]
    weight/=weight.sum()
    ref=np.average(hist,axis=0,weights=weight)
    steps=np.diff(ref,axis=0)/24.
    tang=np.stack((steps[0],(steps[0]+steps[1])*.5,(steps[1]+steps[2])*.5,steps[2]))
    phase_scale=np.linalg.norm(tang,axis=1).mean()
    center=hist.mean(0)
    scale=hist.reshape(-1,hist.shape[-1]).std(axis=0).clip(.05)
    residual=(hist-center)/scale
    temp=max(.01,.025*np.mean(((center[-1]-center[0])/scale)**2),
             .25*np.median(np.mean(residual**2,axis=-1)))
    eye=np.eye(hist.shape[-1])
    W=eye
    if cfg["clock_cov"]:
        noise=sum((v.T*weight) @ v for v in residual.transpose(1,0,2))/4.
        alpha=cfg["clock_cov"]
        W=np.linalg.solve((1-alpha)*eye+alpha*noise/(np.trace(noise)/len(noise)),eye)
        W/=np.trace(W)/len(W)
    orth=hist-ref
    if cfg["phase"]:
        for t in range(4):
            projection=orth[:,t]@tang[t]/max(1e-12,np.sum(tang[t]**2))
            orth[:,t]-=(12*np.tanh(projection/12))[:,None]*tang[t]
    cov=sum((v.T*weight)@v for v in orth.transpose(1,0,2))/4.
    if cfg["predictive"]:
        delay=sum((orth[:,s].T*weight)@orth[:,s+1] for s in range(3))/3.
        adj=delay.T@delay+delay@delay.T
        a=cfg["predictive"]
        cov=(1-a)*cov+a*adj*np.trace(cov)/max(1e-12,np.trace(adj))
    basis=np.linalg.eigh(cov)[1][:,-cfg["rank"]:]
    weights=dict(reference=ref,tangent=tang,basis=basis,phase_unit=phase_scale,clock_reference=center,
                 clock_scale=scale,clock_metric=W,temperature=temp,config=cfg)
    states=[encode(weights,hist[:,t],t) for t in range(4)]
    def slope(x,y,w,regularizer):
        w=w/w.sum()
        a=x*np.sqrt(w[:,None])
        target=y*np.sqrt(w[:,None])
        gram=a@a.T
        return a.T@np.linalg.solve(gram+max(1e-12,regularizer*np.trace(gram))*np.eye(len(gram)),target)
    weights["decoder"]=np.stack([slope(z[:,:cfg["rank"]],side,weight,.12) for z,side in states])
    pooled={}; local={}
    for h in (1,2):
        samples=[(states[s][0],(states[s+h][0]-cfg["carry"]**h*states[s][0])/h) for s in range(4-h)]
        inputs,targets=zip(*samples)
        pooled[h]=slope(np.vstack(inputs),np.vstack(targets),np.tile(weight,4-h),.15)
        local[h]=[slope(x,y,weight,.15) for x,y in samples]
    for h in (1,2):
        a=cfg["shared_horizon"]
        vel=(1-a)*pooled[h]+a*pooled[3-h]
        b=cfg["local"]
        weights["map"+str(h)]=np.stack([cfg["carry"]**h*np.eye(len(vel))+h*((1-b)*vel+b*part)
                                            for part in local[h]])
    return weights


def encode(w,x,s):
    c=w["config"]
    centered=x-w["reference"][s]
    if c["phase"]:
        t=w["tangent"][s]
        phase=12*np.tanh((centered@t)/(12*max(1e-12,t@t)))
        centered=centered-phase[:,None]*t
    z=centered@w["basis"]
    side=centered-z@w["basis"].T
    if c["phase"]:
        z=np.column_stack([z,phase*w["phase_unit"]])
    return z,side


def advance(w,st,s,h):
    return st[0]@w["map"+str(h)][s],st[1]*w["config"]["tail"]**h


def probability(w,x):
    diff=(x[:,None]-w["clock_reference"][:2])/w["clock_scale"]
    dist=np.sum((diff@w["clock_metric"])*diff,axis=-1)/diff.shape[-1]
    mult=np.exp(-(dist-dist.min(1,keepdims=True))/(2*w["temperature"]))
    return mult/mult.sum(1,keepdims=True)


def decode(w,state,s,radius=None):
    c=w["config"]
    z,side=state
    head=z[:,:c["rank"]]
    est=w["reference"][s]+side+head@(w["basis"].T+c["decode_gain"]*w["decoder"][s])
    if c["phase"]:
        est=est+(z[:,-1:]/w["phase_unit"])*w["tangent"][s]
    scale=c["radius"] if radius is None else radius
    return (1-scale)*est+scale*(est-est.mean(1,keepdims=True))/est.std(1,keepdims=True).clip(1e-8)


def forecast(w,x,path):
    p=probability(w,x)
    origins=[encode(w,x,s) for s in (0,1)]
    value=[]
    for s,state in enumerate(origins):
        for h in path:
            state=advance(w,state,s,h)
            s+=h
        value.append(decode(w,state,s))
    return np.sum(p.T[:,:,None]*np.stack(value),axis=0)


def run(args):
    raw=read_npz(args.source)
    panel=read_npz(args.panel)
    x,role,g=audit_panel(raw,panel)
    dev=read_npz(args.run/"development.npz")
    test=read_npz(args.run/"test.npz")
    frozen=json.loads((args.run/"frozen.json").read_text())
    scores=json.loads((args.run/"scores.json").read_text())
    assert scores["panel_sha256"]==hashlib.sha256(args.panel.read_bytes()).hexdigest()
    largest={}
    def check(name,a,b):
        a,b=np.asarray(a),np.asarray(b)
        assert a.shape==b.shape,(name,a.shape,b.shape)
        maximum=float(np.max(np.abs(a-b)))
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9,err_msg=name)
        largest[name]=max(largest.get(name,0.),maximum)
    for role_name,arrays in (("dev",dev),("test",test)):
        src,mid,y,groups,stage=queries(x,role,g,role_name)
        for name,expected in (("source",src),("middle",mid),("truth",y),("groups",groups),("actual",stage)):
            np.testing.assert_array_equal(arrays[name],expected)
        ix=role==role_name
        np.testing.assert_array_equal(arrays["donor"],np.tile(panel["Cuomo_donor"][ix],2))
        np.testing.assert_array_equal(arrays["panel_row"],np.tile(np.flatnonzero(ix),2))
        assert len(src)==36 and len(set(groups))==3
    hist,groups=x[role=="train"],g[role=="train"]
    fits={}
    def fitted(cfg):
        key=tuple(sorted(cfg.items()))
        if key not in fits:
            fits[key]=independent_fit(hist,groups,cfg)
        return fits[key]
    for route,path in (("open",[1,1]),("direct",[2])):
        cur=BASE.copy()
        pred=forecast(fitted(cur),dev["source"],path)
        check("development_forecasts",dev[route+"_0"],pred)
        trace=frozen[route]["trace"]
        assert len(trace)==10
        for j,(key,val) in enumerate(GRID,1):
            proposal=dict(cur,**{key:val})
            nxt=forecast(fitted(proposal),dev["source"],path)
            check("development_forecasts",dev[f"{route}_{j}"],nxt)
            parent_loss=macro(pred,dev["truth"],dev["groups"])[1]
            next_loss=macro(nxt,dev["truth"],dev["groups"])[1]
            row=trace[j-1]
            assert (row["round"],row["key"],row["value"])==(j,key,val)
            accept=next_loss < parent_loss-1e-12
            assert bool(row["accepted"])==accept
            check("trace",row["parent_rmse"],parent_loss)
            check("trace",row["candidate_rmse"],next_loss)
            change=float(np.max(np.abs(nxt-pred)))
            assert change>1e-12
            check("trace",row["max_change"],change)
            if accept:
                cur,pred=proposal,nxt
        assert cur==frozen[route]["config"]
        check("refit_forecasts",forecast(fitted(cur),test["source"],path),test[route])
    for d,idrole in ((dev,"dev"),(test,"test")):
        old=historical(d["source"],hist,groups)
        for ix,col in enumerate(("open","direct")):
            by=[macro(pair[ix],d["truth"],d["groups"])[1] for pair in old]
            best=frozen["historical"]["best_"+col]
            if idrole=="dev":
                assert best==int(np.argmin(by))
                for i,v in enumerate(old):
                    prefix="historical_open_" if col=="open" else "historical_"
                    check("historical_development",v[ix],d[prefix+str(i)])
            else:
                check("historical_test",old[best][ix],d["history_"+col])
    src=test["source"]; y=test["truth"]; actual=test["actual"]; group=test["groups"]
    w=fitted(frozen["open"]["config"])
    do=fitted(frozen["direct"]["config"])
    check("direct_same",forecast(w,src,[2]),test["direct_same"])
    check("open_direct_settings",forecast(do,src,[1,1]),test["open_direct_settings"])
    check("round_zero",forecast(fitted(BASE),src,[1,1]),test["v0"])
    for k,_ in GRID:
        reset=dict(w["config"],**{k:BASE[k]})
        check("module_resets",forecast(fitted(reset),src,[1,1]),test["reset_"+k])
    p=probability(w,src)
    check("posterior",p,test["posterior"])
    check("production_posterior",official_time(src,hist),test["production_posterior"])
    check("accuracy",np.mean(p.argmax(1)==actual),scores["origin_accuracy"])
    check("time_mae",np.mean(24*np.abs(p[:,1]-actual)),scores["expected_stage_mae_hours"])
    check("production_accuracy",np.mean(test["production_posterior"].argmax(1)==actual),scores["clock_production_accuracy"])
    check("weighted_clock_reference",p@w["reference"][2:],test["clock_reference"])
    path0=[encode(w,src,s) for s in (0,1)]
    path1=[advance(w,z,s,1) for s,z in enumerate(path0)]
    path2=[advance(w,z,s+1,1) for s,z in enumerate(path1)]
    def combine(pieces,levels,weight=p):
        return sum(weight[:,j,None]*decode(w,st,s) for j,(s,st) in enumerate(zip(levels,pieces)))
    z_only=lambda st:(st[0],np.zeros_like(st[1]))
    tail_only=lambda st:(np.zeros_like(st[0]),st[1])
    moms=[encode(w,test["middle"],s) for s in (1,2)]
    targets=[encode(w,y,s) for s in (2,3)]
    blank=[tuple(np.zeros_like(v) for v in st) for st in path1]
    hard=np.eye(2)[p.argmax(1)]; true=np.eye(2)[actual]
    controlled=dict(open=combine(path2,(2,3)),step1=combine(path1,(1,2)),
        hard_origin=combine(path2,(2,3),hard),oracle_origin=combine(path2,(2,3),true),
        uniform_origin=combine(path2,(2,3),np.full_like(p,.5)),
        decoded_origin=combine(path0,(0,1)),projected_origin=combine(list(map(z_only,path0)),(0,1),true),
        projected_end=combine(list(map(z_only,targets)),(2,3),true),
        on_target_decoder=combine(targets,(2,3),true),
        remove_tail=combine(list(map(z_only,path2)),(2,3)),remove_latent=combine(list(map(tail_only,path2)),(2,3)),
        decoder_no_radius=sum(p[:,j,None]*decode(w,st,j+2,radius=0.) for j,st in enumerate(path2)))
    for name,states in (("no_first_update",path0),("measured_restart",moms),("constant_middle",blank)):
        controlled[name]=combine([advance(w,z,s+1,1) for s,z in enumerate(states)],(2,3))
    for name,pred in controlled.items():
        check("held_module_controls",pred,test[name])
    for name in ("swap_whole","swap_update","swap_constant_update"):
        output=[]
        for i in range(len(src)):
            peer=np.flatnonzero((group==group[i])&(actual==actual[i])&(np.arange(len(src))!=i))
            counter=[]
            for s in (0,1):
                st=[]
                for v0,v1 in zip(path0[s],path1[s]):
                    st.append(v1[peer] if name=="swap_whole" else v0[i]-v0[peer]+(v1[peer] if name=="swap_update" else 0.))
                counter.append(decode(w,advance(w,tuple(st),s+1,1),s+2))
            alt=sum(p[i,s]*counter[s] for s in (0,1))
            output.append(np.sqrt(((alt-y[i])**2).mean(1)).mean())
        check("swap_rmse",output,test[name+"_error"])
    for name,stats in scores["metrics"].items():
        if name.endswith("_error"):
            by={str(s):float(np.mean(test[name][group==s])) for s in set(group)}
            val=np.mean(list(by.values()))
        else:
            truth=test["middle"] if name=="step1" else src if name in ("projected_origin","decoded_origin") else y
            by,val=macro(test[name],truth,group)
        assert set(by)==set(stats["groups"])
        for gi,v in by.items():check("per_culture_rmse",v,stats["groups"][gi])
        check("macro_rmse",val,stats["macro"])
    # Exercise the serialized public model and physical continuation, including batch composition invariance.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent/"main"))
    from model import World
    weights=World.load(args.run/"weights.npz")
    genes=raw["genes"]
    np.testing.assert_array_equal(weights.a["genes"],genes)
    check("clean_refit_reference",weights.a["reference"],w["reference"])
    check("clean_refit_clock_metric",weights.a["clock_metric"],w["clock_metric"])
    deployed,posterior=weights.rollout(src,genes)
    check("serialized_world",deployed[:,-1],test["open"])
    check("serialized_world",deployed[:,0],test["step1"])
    check("serialized_world",posterior,test["posterior"])
    prob,start=weights.initial_state(src,genes,(24.,24.))
    middle=tuple(weights.step(z,24.) for z in start)
    finished=tuple(weights.step(z,24.) for z in middle)
    check("continued_state",weights.readout(finished,prob),deployed[:,-1])
    shuffled=np.random.default_rng(769).permutation(len(src))
    for picked in (shuffled,[5],list(shuffled[:4])+[5]):
        pred,post=weights.rollout(src[picked],genes)
        check("batch_composition",pred,deployed[picked]);check("batch_composition",post,posterior[picked])
    return dict(studies=1,held_cultures=3,train_histories=len(hist),test_queries=len(src),
                candidates_refitted=20,historical_development_predictions=26,endpoint_metrics=len(scores["metrics"]),
                module_resets=10,matched_direct=scores["metrics"]["history_direct"]["macro"],
                rmse={k:scores["metrics"][k]["macro"] for k in ("open","direct","direct_same","history_direct")},
                max_absolute_error_by_check=largest,verified_native_feature_names=len(genes),
                held_endpoint_available_to_independent_training=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("source","panel","run","out"):ap.add_argument("--"+key,type=Path,required=True)
    args=ap.parse_args()
    out=run(args)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(out))
