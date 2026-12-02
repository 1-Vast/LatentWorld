"""Domain readouts of frozen states, with separate development and replay passes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from src.world.blocks import masked_mean
from src.world.data import Archive
from src.world.trajectory import advance, load_stepper

PRIOR=ROOT/"research/2026-12-02-core-integration"
PANELS={"Jerber":(PRIOR/"production/inputs/edges.npz",PRIOR/"production/artifacts/base.pt"),
        "sciPlex":(PRIOR/"drug/chains.npz",PRIOR/"drug/b-19-inherit.pt")}
ALPHAS=(.1,1.,10.,100.,1000.)
torch.set_num_threads(1)


def digest(path):
    content=path.read_text(encoding="utf8").encode("utf8") if path.suffix in (".md",".json") else path.read_bytes()
    return hashlib.sha256(content).hexdigest()


def protocol(archive, rows, hours, elapsed):
    d=archive.data
    t=np.asarray(hours).reshape(-1,1)/72
    phase=np.eye(4)[d["event"][rows]]
    pieces=[t, np.asarray(elapsed).reshape(-1,1)/72,phase]
    if "action_fp_x" in d:
        xp=np.where(d["action_fp_mask"][rows],d["action_fp_x"][rows],0)
        dose=np.log1p(d["intensity"][rows,None])
        pieces.extend([xp,dose,xp*dose,xp*t,dose*t])
    return np.column_stack(pieces)


@torch.no_grad()
def extract(panel, roles):
    file,weight=PANELS[panel]
    a=Archive(file,"endpoint")
    m,_,stats=load_stepper(weight)
    ix=np.stack([p for p in a.trajectories if a.splits[p[0]] in roles])
    assert ix.shape[1]==2
    first,second=ix.T
    b,c=[a.batch(r,stats,"cpu") for r in ix.T]
    w=m.world
    snapshots=[b["source"],b["target"],c["target"]]
    measured=[w.initial_state(s) for s in snapshots]
    state1=advance(m,measured[0],b,a.source_kind)
    state2=advance(m,state1,c,"pretreatment")
    restarted=advance(m,measured[1],c,"pretreatment")

    def rna(x,valid):
        if panel=="sciPlex":
            x=stats.inverse(x)
        return masked_mean(x,valid).numpy().astype(float)

    def decode(z):
        return rna(w.decode(z["z"]),z["valid"])

    def stacked(items):
        return np.stack(items,axis=1)

    x=stacked([rna(s["x"],s["valid"]) for s in snapshots])
    sx=stats.inverse(b["source"]["x"]) if panel=="sciPlex" else b["source"]["x"]
    var=masked_mean((sx-torch.as_tensor(x[:,0,None],dtype=sx.dtype)).square(),b["source"]["valid"]).numpy()
    zm=stacked([w.state_mean(s).numpy() for s in measured])
    zp=stacked([w.state_mean(s).numpy() for s in (state1,state2)])
    h=a.data["elapsed_hours"][ix]
    plan=stacked([protocol(a,ix[:,j],h[:,:j+1].sum(1),h[:,j]) for j in range(2)])
    # The action, dose, and state-independent stage schedule on these paths
    # are constant within each interval. The second action continues the first.
    if panel=="sciPlex":
        assert np.array_equal(a.data["condition_id"][first],a.data["condition_id"][second])
        assert np.array_equal(a.data["intensity"][first],a.data["intensity"][second])
        assert np.all(a.data["event"][ix]==[1,2])
    step=stacked([protocol(a,ix[:,j],h[:,j],h[:,j]) for j in range(2)])
    group=(a.data["condition_id"] if panel=="sciPlex" else a.groups)[first]
    return dict(x=x,z=zm,pz=zp,native=stacked([decode(state1),decode(state2)]),
                observed_decode=stacked([decode(s) for s in measured]),restart=stacked([decode(state1),decode(restarted)]),
                plan=plan,step=step,var=var,split=a.splits[first],group=group,
                path=a.data["trajectory_id"][first],row=ix)


def ridge(x,y,alpha):
    x=np.asarray(x,dtype=float)
    center=x.mean(0)
    scale=x.std(0)
    use=scale>1e-7
    a=(x[:,use]-center[use])/scale[use]
    bias=y.mean(0); out=y-bias
    if a.shape[1]>len(a):
        w=a.T@np.linalg.solve(a@a.T+np.eye(len(a))*alpha,out)
    else:
        w=np.linalg.solve(a.T@a+np.eye(a.shape[1])*alpha,a.T@out)
    return center,scale,use,w,bias


def macro(pred,truth,groups):
    err=np.sqrt(((pred-truth)**2).mean(-1))
    return np.mean([err[groups==g].mean(0) for g in np.unique(groups)],axis=0)


def cat(*parts):
    return np.column_stack(parts)


def candidates(i,d,previous,alpha,stored=None):
    x,z,pz,p=d["x"],d["z"],d["pz"],d["plan"]
    train=d["split"]=="train"
    y=x[:,1:]
    parameters={}
    def head(key,features,truth):
        names=[key+"_"+v for v in ("center","scale","use","weights","bias")]
        if stored is None:
            parameters.update(zip(names,ridge(features,truth,alpha)))
        else:
            parameters.update((name,stored[name]) for name in names)
        center,scale,use,w,bias=[parameters[name] for name in names]
        return lambda v: ((v[:,use]-center[use])/scale[use])@w+bias
    if i==1:
        return x[:,0,None]+d["native"]-d["observed_decode"][:,0,None],{},parameters
    if i==2:
        parameters["mean"]=(y[train]-previous[train]).mean(0) if stored is None else stored["mean"]
        return previous+parameters["mean"],{},parameters
    if i==3:
        f=head("decoder",z[train].reshape(-1,z.shape[-1]),x[train].reshape(-1,x.shape[-1]))
        return np.stack([f(pz[:,h]) for h in range(2)],1),{
            "oracle_domain":np.stack([f(z[:,h]) for h in (1,2)],1),
            "reconstructed_origin":f(z[:,0])},parameters
    if i==4:
        parameters["mean"]=y[train].mean(0) if stored is None else stored["mean"]
        return np.broadcast_to(parameters["mean"],y.shape),{},parameters
    if i==9:
        def inputs(start,plan):
            return cat(start,plan,start*plan[:,0,None])
        trans=np.concatenate([inputs(x[train,h],d["step"][train,h]) for h in range(2)])
        target=np.concatenate([y[train,h] for h in range(2)])
        f=head("step",trans,target)
        one=f(inputs(x[:,0],d["step"][:,0]))
        two=f(inputs(one,d["step"][:,1]))
        return np.stack([one,two],1),{"linear_restart":np.stack([one,f(inputs(x[:,1],d["step"][:,1]))],1)},parameters
    pred=[]
    for h in range(2):
        if i==5:
            src=pz[:,h]
        elif i==6:
            src=z[:,0]
        elif i==7:
            src=x[:,0]
        else:
            src=cat(x[:,0],d["var"],z[:,0])
            if i==10:
                src=cat(src,pz[:,h]-z[:,0])
        f=cat(src,p[:,h])
        pred.append(head("h"+str(h),f[train],y[train,h])(f))
    return np.stack(pred,1),{},parameters


def score(p,d,role):
    select=d["split"]==role
    return macro(p[select],d["x"][select,1:],d["group"][select]).tolist()


def experiment(panel,locked=None,stored=None):
    roles=("train","val") if locked is None else (("test",) if stored is not None else ("train","val","test"))
    d=extract(panel,roles)
    previous=d["native"]
    sequence=[]
    pred={"native":previous,"persistence":np.repeat(d["x"][:,:1],2,axis=1),
          "oracle_native":d["observed_decode"][:,1:],"restart":d["restart"]}
    diagnostics={}
    weights={}
    for i in range(1,11):
        choices=ALPHAS if i in (3,5,6,7,8,9,10) else (1.,)
        if locked is not None:
            choices=(locked[i-1]["alpha"],)
        options=[]
        for a in choices:
            prefix=f"round{i:02d}_"
            params=None if stored is None else {k[len(prefix):]:v for k,v in stored.items() if k.startswith(prefix)}
            candidate,more,trained=candidates(i,d,previous,a,params)
            val=score(candidate,d,"val") if locked is None else locked[i-1]["candidate_val"]
            options.append((np.mean(val),a,val,candidate,more,trained))
        _,a,val,candidate,more,trained=min(options,key=lambda v:v[0])
        weights.update((prefix+k,v) for k,v in trained.items())
        best_mix=0.
        if locked is None:
            best_score=np.mean(score(previous,d,"val"))
            mixscore,mix=min((np.mean(score((1-m)*previous+m*candidate,d,"val")),m) for m in (.5,1.))
            if mixscore < best_score*(1-.001): best_mix=mix
        else:
            best_mix=locked[i-1]["mix"]
        previous=(1-best_mix)*previous+best_mix*candidate
        pred[f"round{i:02d}"]=candidate
        pred[f"kept{i:02d}"]=previous
        diagnostics.update(more)
        if locked is None:
            sequence.append(dict(round=i,alpha=a,mix=best_mix,candidate_val=val,kept_val=score(previous,d,"val")))
    pred.update({k:v for k,v in diagnostics.items() if k!="reconstructed_origin"})
    if locked is None:
        np.savez_compressed(HERE/(panel+"-readouts.npz"),**weights)
        return sequence
    blind=d["split"]=="test"
    arrays={**{k:v[blind] for k,v in pred.items()},"truth":d["x"][blind,1:],"origin":d["x"][blind,0],
            "group":d["group"][blind],"trajectory":d["path"][blind],"archive_rows":d["row"][blind],
            "origin_decoded":d["observed_decode"][blind,0],"origin_domain":diagnostics["reconstructed_origin"][blind]}
    np.savez_compressed(HERE/(panel+"-predictions.npz"),**arrays)
    def origin(name):
        return float(macro(arrays[name],arrays["origin"],arrays["group"]))
    archive=Archive(PANELS[panel][0],"endpoint")
    origins=np.array([p[0] for p in archive.trajectories])
    groups=(archive.data["condition_id"] if panel=="sciPlex" else archive.groups)[origins]
    split=archive.splits[origins]
    return dict(matrix={k:score(v,d,"test") for k,v in pred.items()},
                origin_native=origin("origin_decoded"),origin_domain=origin("origin_domain"),
                group_counts={s:len(set(groups[split==s])) for s in ("train","val","test")},
                history_counts={s:int((split==s).sum()) for s in ("train","val","test")})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("develop","test"))
    phase=ap.parse_args().phase
    fingerprints={str(f.relative_to(ROOT)):digest(f) for pair in PANELS.values() for f in pair}
    fingerprints["protocol"]=digest(HERE/"PROTOCOL.md")
    choice=HERE/"development.json"
    if phase=="develop":
        result=dict(fingerprints=fingerprints,panels={p:experiment(p) for p in PANELS})
        result["readout_sha256"]={p:digest(HERE/(p+"-readouts.npz")) for p in PANELS}
        out=choice
    else:
        frozen=json.loads(choice.read_text(encoding="utf8"))
        assert frozen["fingerprints"]==fingerprints
        panels={}
        for p in PANELS:
            if "readout_sha256" in frozen:
                path=HERE/(p+"-readouts.npz")
                assert digest(path)==frozen["readout_sha256"][p]
                with np.load(path,allow_pickle=False) as weights:
                    panels[p]=experiment(p,frozen["panels"][p],dict(weights))
            else:
                panels[p]=experiment(p,frozen["panels"][p])
        result=dict(development_sha256=digest(choice),panels=panels)
        out=HERE/"scores.json"
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(out)


if __name__=="__main__":
    main()
