"""Frozen Cuomo comparison with candidate-specific latent state and two 24-hour moves."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from model import Config, ROUNDS, World, fit, ridge


def save(path,v):
    path.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")


def macro(pred,truth,groups):
    err=np.sqrt(np.mean((pred-truth)**2,axis=1))
    per={str(g):float(err[groups==g].mean()) for g in np.unique(groups)}
    return float(np.mean(list(per.values()))),per


def query(x,groups,donors,idx):
    t=x[idx]
    return dict(source=np.concatenate([t[:,0],t[:,1]]),middle=np.concatenate([t[:,1],t[:,2]]),
                truth=np.concatenate([t[:,2],t[:,3]]),groups=np.tile(groups[idx],2),
                donor=np.tile(donors[idx],2),actual=np.repeat([0,1],len(t)),
                panel_row=np.tile(np.flatnonzero(idx),2))


def runroute(world,q,route):
    return world.rollout(q["source"],world.a["genes"],(24.,24.) if route=="open" else (48.,))[0][:,-1]


def develop(tr,g,genes,clock,q,route,store):
    config=Config()
    current=runroute(fit(tr,g,genes,config,clock),q,route)
    store[route+"_0"]=current
    trace=[]
    for j,(key,val) in enumerate(ROUNDS,1):
        candidate=replace(config,**{key:val})
        forecast=runroute(fit(tr,g,genes,candidate,clock),q,route)
        old=macro(current,q["truth"],q["groups"])[0]
        new=macro(forecast,q["truth"],q["groups"])[0]
        activity=float(np.abs(forecast-current).max())
        if not np.isfinite(activity) or activity<=1e-12:
            raise RuntimeError(("inactive development comparison",route,j,activity))
        accepted=new<old-1e-12
        trace.append(dict(round=j,key=key,value=val,parent_rmse=old,candidate_rmse=new,
                          max_change=activity,accepted=accepted))
        store[route+"_"+str(j)]=forecast
        if accepted:
            config,current=candidate,forecast
    return config,dict(trace=trace,config=asdict(config))


def history(tr,g,clock,q):
    features=clock.features
    x=q["source"]
    w=np.array([1/np.sum(g==i) for i in g]);w/=w.sum()
    ref=np.average(tr,axis=0,weights=w)
    r=tr-ref
    mass=clock.rollout(torch.from_numpy(x),[24.,24.],feature_names=features,condition_id=clock.condition_id,
                       encode=lambda x,s:x,step=lambda x,t:x,decode=lambda x,s:x).probability
    configs=[(c,s) for c in (0.,.25,.5,.75,1.) for s in (0.,.5,1.) if c<1 or s==0]
    bank={}
    for h in (1,2):
        m=4-h
        bank[h]=[ridge(r[:,i],r[:,i+h],w,1.) for i in range(m)]
        bank[h].append(ridge(r[:,:m].reshape(-1,x.shape[1]),r[:,h:].reshape(-1,x.shape[1]),np.repeat(w,m),1.))
    open_,direct=[],[]
    for carry,specific in configs:
        predictions={}
        for h in (1,2):
            mat=[carry*np.eye(x.shape[1])+(1-carry)*(specific*s+(1-specific)*bank[h][-1]) for s in bank[h][:-1]]
            branches=[]
            for s in range(2):
                state=x-ref[s]
                for k in range(s,s+2,h):state=state@mat[k]
                branches.append(ref[s+2]+state)
            predictions[h]=np.einsum("ns,sng->ng",mass,np.stack(branches))
        open_.append(predictions[1]);direct.append(predictions[2])
    return configs,open_,direct,mass


def diagnose(w,q):
    x,mid,target=q["source"],q["middle"],q["truth"]
    p,st=w.initial_state(x,w.a["genes"])
    st1=tuple(w.step(state,24) for state in st)
    def advance(states):
        return tuple(w.step(s,24) for s in states)
    def mixed(states,mass=p):
        return w.readout(states,mass)
    def replace_parts(states,cb):
        return tuple((*(cb(z,t,s)),s) for z,t,s in states)
    step2=advance(st1)
    read=lambda v,prob:np.einsum("ns,sng->ng",prob,np.stack(v))
    n,g=x.shape
    uniform=np.full_like(p,1/p.shape[1])
    onehot=np.eye(p.shape[1])
    carried=tuple((z,t,s+1) for z,t,s in st)
    zeros=replace_parts(st1,lambda z,t,s:(np.zeros_like(z),np.zeros_like(t)))
    true_end=tuple(w.encode(target,s+2) for s in range(2))
    true_mid=tuple(w.encode(mid,s+1) for s in range(2))
    pp=dict(step1=mixed(st1),posterior=p,open=mixed(step2),hard_origin=mixed(step2,onehot[p.argmax(1)]),
            uniform_origin=mixed(step2,uniform),oracle_origin=mixed(step2,onehot[q["actual"]]),
            clock_reference=p@w.a["reference"][2:],constant_middle=mixed(advance(zeros)),
            no_first_update=mixed(advance(carried)),measured_restart=mixed(advance(true_mid)),
            on_target_decoder=mixed(true_end,onehot[q["actual"]]),decoded_origin=mixed(st),
            remove_tail=mixed(replace_parts(step2,lambda z,t,s:(z,np.zeros_like(t)))),
            remove_latent=mixed(replace_parts(step2,lambda z,t,s:(np.zeros_like(z),t))),
            decoder_no_radius=read([w.decode(s,radius=0.) for s in step2],p))
    # Isolate PCA compression without the tail (which can exactly encode the complement).
    pp["projected_origin"]=mixed(replace_parts(st,lambda z,t,s:(z,np.zeros_like(t))),onehot[q["actual"]])
    pp["projected_end"]=mixed(replace_parts(true_end,lambda z,t,s:(z,np.zeros_like(t))),onehot[q["actual"]])
    wrong={key:[] for key in ("swap_update","swap_whole","swap_constant_update")}
    for i in range(n):
        peers=np.flatnonzero((q["groups"]==q["groups"][i])&(q["actual"]==q["actual"][i])&(np.arange(n)!=i))
        assert len(peers)>0
        for key,entries in wrong.items():
            swapped=[]
            for (az,at,s0),(bz,bt,s1) in zip(st,st1):
                if key=="swap_whole":
                    nz,nt=bz[peers],bt[peers]
                elif key=="swap_constant_update":
                    nz,nt=az[i]-az[peers],at[i]-at[peers]
                else:
                    nz,nt=az[i]+bz[peers]-az[peers],at[i]+bt[peers]-at[peers]
                swapped.append(w.decode(w.step((nz,nt,s1),24)))
            alt=np.einsum("s,sng->ng",p[i],np.stack(swapped))
            entries.append(float(np.sqrt(np.mean((alt-target[i])**2,axis=1)).mean()))
    pp.update({k+"_error":np.array(v) for k,v in wrong.items()})
    return pp


def main(args):
    sys.path.insert(0,str(args.core))
    from src.world.physical_time import StageClock
    with np.load(args.panel,allow_pickle=False) as d:
        x,g,donor,split=(d["Cuomo_"+k] for k in ("x","group","donor","split"))
        np.testing.assert_array_equal(d["Cuomo_hours"],[24.,24.,24.])
        x=x.astype(float)
    genes=np.array([f"axis_{i}" for i in range(x.shape[-1])])
    if args.feature_panel:
        with np.load(args.feature_panel,allow_pickle=False) as f:
            genes=f[args.gene_key]
            with np.load(args.panel,allow_pickle=False) as d:
                xx=f["cu_mean"][d["Cuomo_rows"]].astype(float)
            xx=(xx-xx.mean(-1,keepdims=True))/np.maximum(xx.std(-1,keepdims=True),1e-8)
            np.testing.assert_allclose(xx,x,atol=4e-6,rtol=1e-6)
        assert genes.shape==(x.shape[2],) and len(set(genes))==len(genes)
    ix=split=="train"
    roles=("train","dev","test")
    for j,role in enumerate(roles):
        for prev in roles[:j]:
            assert not set(g[split==role]) & set(g[split==prev])
            assert not set(donor[split==role]) & set(donor[split==prev])
    tr,gg=x[ix],g[ix]
    clock=StageClock.fit(tr,[0.,24.,48.,72.],feature_names=genes.tolist(),condition_id="Cuomo")
    dev=query(x,g,donor,split=="dev")
    assert [len(set(g[split==r])) for r in roles]==[8,3,3]
    args.out.mkdir(parents=True,exist_ok=True)
    store=dict(dev)
    choices={}
    frozen={}
    for route in ("open","direct"):
        choices[route],frozen[route]=develop(tr,gg,genes,clock,dev,route,store)
    grid,oldopen,olddirect,_=history(tr,gg,clock,dev)
    selected={}
    for key,variants in (("open",oldopen),("direct",olddirect)):
        errs=[macro(v,dev["truth"],dev["groups"])[0] for v in variants]
        selected[key]=int(np.argmin(errs))
        for j,arr in enumerate(variants):store[("historical_open_" if key=="open" else "historical_")+str(j)]=arr
    frozen["historical"]=dict(configs=grid,best_direct=selected["direct"],best_open=selected["open"])
    np.savez_compressed(args.out/"development.npz",**store)
    save(args.out/"frozen.json",frozen)

    world=fit(tr,gg,genes,choices["open"],clock)
    direct=fit(tr,gg,genes,choices["direct"],clock)
    world.save(args.out/"weights.npz");direct.save(args.out/"direct-weights.npz")
    test=query(x,g,donor,split=="test")
    grid,oo,od,mass=history(tr,gg,clock,test)
    pp=diagnose(world,test)
    pp["direct"]=runroute(direct,test,"direct")
    pp["direct_same"]=runroute(world,test,"direct")
    pp["open_direct_settings"]=runroute(direct,test,"open")
    pp["history_direct"]=od[selected["direct"]];pp["history_open"]=oo[selected["open"]]
    pp["production_posterior"]=mass
    pp["v0"]=runroute(fit(tr,gg,genes,Config(),clock),test,"open")
    # Frozen one-setting reversions retain the rest of the selected configuration.
    for key,value in ROUNDS:
        arm=replace(choices["open"],**{key:getattr(Config(),key)})
        pp["reset_"+key]=runroute(fit(tr,gg,genes,arm,clock),test,"open")
    with np.load(args.out/"weights.npz",allow_pickle=False) as source:
        assert source["genes"].shape==genes.shape
    reload=World.load(args.out/"weights.npz")
    rebuilt,post=reload.rollout(test["source"],genes)
    delta=max(float(np.max(abs(rebuilt[:,0]-pp["step1"]))),float(np.max(abs(rebuilt[:,-1]-pp["open"]))),
              float(np.max(abs(post-pp["posterior"]))))
    assert delta<1e-12
    np.savez_compressed(args.out/"test.npz",**test,**pp)
    np.savez_compressed(args.out/"example.npz",source=test["source"][:1],genes=genes)
    np.savez_compressed(args.out/"expected.npz",prediction=rebuilt[:1],origin_probability=post[:1])
    scores={}
    for k,v in pp.items():
        if k.endswith("posterior"):continue
        if k.endswith("_error"):
            by={str(s):float(v[test["groups"]==s].mean()) for s in np.unique(test["groups"])}
            scores[k]=dict(macro=float(np.mean(list(by.values()))),groups=by)
            continue
        y=(test["middle"] if k=="step1" else test["source"] if k in ("decoded_origin","projected_origin") else test["truth"])
        value,by=macro(v,y,test["groups"])
        scores[k]=dict(macro=value,groups=by)
    result=dict(unit="culture experiment",queries=len(test["truth"]),metrics=scores,
                panel_sha256=sha256(args.panel.read_bytes()).hexdigest(),feature_names=genes.tolist(),
                origin_accuracy=float((post.argmax(1)==test["actual"]).mean()),
                expected_stage_mae_hours=float(np.mean(abs(post[:,1]-test["actual"]))*24),
                clock_production_accuracy=float((mass.argmax(1)==test["actual"]).mean()),
                continuation_max_error=delta)
    save(args.out/"scores.json",result)
    print(json.dumps({k:scores[k]["macro"] for k in ("open","direct_same","direct","history_direct","history_open","uniform_origin","oracle_origin")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("core","panel","out"):p.add_argument("--"+opt,type=Path,required=True)
    p.add_argument("--feature-panel",type=Path)
    p.add_argument("--gene-key",default="cu_gene")
    main(p.parse_args())
