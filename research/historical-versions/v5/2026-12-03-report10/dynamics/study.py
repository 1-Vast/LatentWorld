"""Develop an unrestricted base transition and compare it with a midpoint-supervised direct map."""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np


@dataclass(frozen=True)
class Settings:
    mode: str = "none"
    share: float = 0
    penalty: float = .2
    complete: bool = False
    scale: float = 1
    terminal: float = 0


ROUNDS = [("mode", v) for v in ("scalar", "diagonal", "full", "mixed")] + [
    ("share", 1.), ("penalty", .04), ("complete", True), ("scale", .65),
    ("terminal", .5), ("penalty", .8)]
PANELS = {"cuomo": "cuomo", "muscle_strict": "muscle_strict",
          "muscle_strict_reserved": "muscle_strict"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def mat(x, y, group, mode, penalty):
    w = weights(group)
    n_genes = x.shape[1]
    gram = x.T @ (w[:, None] * x)
    xy = x.T @ (w[:, None] * y)
    total = max(np.trace(gram), 1e-12)
    scalar = np.eye(n_genes) * (np.trace(xy) / ((1 + penalty) * total))
    if mode == "scalar":
        return scalar
    diag = np.diag((np.diag(xy) + np.diag(scalar) * penalty * total / n_genes)
                   / (np.diag(gram) + penalty * total / n_genes))
    if mode == "diagonal":
        return diag
    full = np.linalg.solve(gram + penalty * total * np.eye(n_genes), xy)
    return full if mode == "full" else .5 * (full + diag)


def frozen_maps(q, model, cfg):
    stage, ref, u = q["stage"], model["reference"], model["axes"]
    g = q["groups"]
    a, b, c = q["x0"] - ref[stage], q["middle"] - ref[stage+1], q["y"] - ref[stage+2]
    # Direct uses the same measured middle to learn the second increment from the origin.
    pool = ridge(a, (c-b) @ u, g, cfg["penalty"])
    side = []
    for s in range(len(ref)-2):
        take = stage == s
        local = ridge(a[take], (c-b)[take] @ u, g[take], cfg["penalty"]) if take.any() else pool
        coef = (1-cfg["local"])*pool + cfg["local"]*local
        taper = ((1-cfg["taper"]) + cfg["taper"]*np.sqrt(model["energy"]/model["energy"][0])
                 if u.shape[1] else np.empty(0))
        side.append(cfg["gain"]*(coef*taper) @ u.T)
    eye = np.eye(a.shape[1])
    return (a, b, c), (eye+model["first"][:-2] @ u.T, eye+model["second"][1:-1] @ u.T,
                      np.asarray(side))


def batch_apply(x, maps, stage):
    return np.einsum("ni,nij->nj", x, maps[stage], optimize=True)


def modify(cfg, route, train, obs, basis, axes):
    a,b,c = obs
    first, second, direct = basis
    s,g = train["stage"],train["groups"]
    second_map = second.copy() if route == "open" else direct.copy()
    if cfg.mode == "none":
        return first,second_map
    perpendicular = np.eye(a.shape[1]) - axes @ axes.T
    project = np.eye(a.shape[1]) if cfg.complete else perpendicular
    xin, label = (b, c) if route == "open" else (a, c-b)
    r1 = b - batch_apply(a, first, s)
    r2 = label - batch_apply(xin, second_map, s)
    b1 = mat(a,r1,g,cfg.mode,cfg.penalty)
    b2 = mat(xin,r2,g,cfg.mode,cfg.penalty)
    shared = mat(np.vstack((a,xin)), np.vstack((r1,r2)), np.tile(g,2), cfg.mode,cfg.penalty)
    m1 = first + cfg.scale * ((1-cfg.share)*b1+cfg.share*shared) @ project
    m2 = second_map + cfg.scale * ((1-cfg.share)*b2+cfg.share*shared) @ project
    if cfg.terminal:
        est_mid = batch_apply(a,m1,s)
        x2 = est_mid if route == "open" else a
        forecast = batch_apply(x2,m2,s)
        if route == "direct":
            forecast += est_mid
        m2 += cfg.terminal * mat(x2,c-forecast,g,cfg.mode,cfg.penalty) @ project
    return m1,m2


def rollout(q, model, maps, route, kind="normal"):
    src, ref = q["x0"], model["reference"]
    p=posterior(model,src)
    component, mids = [], []
    for s in range(p.shape[1]):
        a=src-ref[s]
        b=a @ maps[0][s]
        mids.append(b+ref[s+1])
        if kind=="skip":
            b=a
        elif kind=="restart":
            b=q["middle"]-ref[s+1]
        out=b @ maps[1][s] if route=="open" else b+a @ maps[1][s]
        component.append(out+ref[s+2])
    mix=lambda parts: np.einsum("ns,sng->ng",p,np.stack(parts))
    return mix(component),mix(mids)


def endpoint_adjust(q, model, k):
    x,ref=q["x0"],model["reference"]
    p=posterior(model,x)
    diff=x-p @ ref[:-2]
    u=model["axes"]
    return q["open"] + (k-1)*(diff-(diff @ u) @ u.T)


def propose(incumbent, change):
    name,value=change
    base=replace(incumbent,mode="scalar") if incumbent.mode=="none" and name!="mode" else incumbent
    return replace(base,**{name:value})


def develop(old, source, target):
    panel=load_panel(source, old.parent.name=="cuomo")
    lock=read(old/"freeze.json")
    train_ids=lock["roles"]["train"]
    mask=np.isin(panel["ids"],train_ids)
    assert set(panel["ids"][mask])==set(train_ids)
    pos=[panel["genes"].tolist().index(g) for g in lock["features"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        raw=panel["rep"][...,pos].astype(float)
        raw=(raw-raw.mean(-1,keepdims=True))/raw.std(-1,keepdims=True)
        x=np.nanmean(raw,axis=2)
        halves=np.stack([np.nanmean(raw[:,:,i::2],axis=2) for i in (0,1)],axis=2)
    q=query(panel,mask,x,halves)
    dev=arrays(old/"dev.npz")
    assert set(dev["ids"])==set(lock["roles"]["dev"])
    assert not (set(dev["donors"]) & set(q["donors"]))
    model=arrays(old/"open_model.npz")
    obs,basis=frozen_maps(q,model,lock["settings"]["open"])
    target.mkdir(parents=True,exist_ok=True)
    scorem=lambda z: float(np.mean((z-dev["y"])**2))
    grid=[0.,.25,.5,.75,1.]
    ks=min(grid,key=lambda v:scorem(endpoint_adjust(dev,model,v)))
    trace={"endpoint_keep":ks, "archive":sha(old/"freeze.json"),"source":sha(source)}
    saved, devpred={}, {}
    for route in ("open","direct"):
        cfg=Settings()
        get=lambda v:modify(v,route,q,obs,basis,model["axes"])
        maps=get(cfg)
        pred,_=rollout(dev,model,maps,route)
        if route=="open":
            np.testing.assert_allclose(pred,dev["open"],atol=1e-12,rtol=0)
        incumbent_score=score(pred,dev)
        devpred[route+"_base"]=pred
        runs=[]
        for i,change in enumerate(ROUNDS,1):
            cand=propose(cfg,change)
            proposal=get(cand)
            p,_=rollout(dev,model,proposal,route)
            err=score(p,dev)
            dist=float(np.max(np.abs(p-pred)))
            take=err<incumbent_score-1e-12
            runs.append(dict(round=i,incumbent_rmse=incumbent_score,candidate_rmse=err,
                             candidate=asdict(cand), accepted=take, max_change=dist))
            devpred[f"{route}_r{i:02}"]=p
            if take:
                pred,incumbent_score,maps,cfg=p,err,proposal,cand
        trace[route]=dict(settings=asdict(cfg), rounds=runs)
        saved.update({route+"_first":maps[0],route+"_second":maps[1]})
    np.savez_compressed(target/"maps.npz",**saved)
    np.savez_compressed(target/"development.npz",**devpred,y=dev["y"],ids=dev["ids"])
    trace["maps"]=sha(target/"maps.npz")
    write(target/"selection.json",trace)


def evaluate(old,target):
    trace=read(target/"selection.json")
    assert sha(target/"maps.npz")==trace["maps"]
    m=arrays(target/"maps.npz")
    model=arrays(old/"open_model.npz")
    q=arrays(old/"test.npz")
    lock=read(old/"freeze.json")
    assert set(q["ids"])==set(lock["roles"]["test"])
    assert not(set(lock["roles"]["train"])&set(q["ids"]))
    pred={"original":q["open"],"ridge":q["ridge"],"archived_direct":q["direct"],
          "pdf_endpoint":endpoint_adjust(q,model,trace["endpoint_keep"])}
    mid={}
    for route in ("open","direct"):
        maps=m[route+"_first"],m[route+"_second"]
        pred[route],mid[route+"_middle"]=rollout(q,model,maps,route)
        if route=="open":
            pred["skip"],_=rollout(q,model,maps,route,"skip")
            pred["restart"],_=rollout(q,model,maps,route,"restart")
    np.savez_compressed(target/"held.npz",ids=q["ids"],donors=q["donors"],stage=q["stage"],
                        y=q["y"],middle=q["middle"],x0=q["x0"],axes=model["axes"],**pred,**mid)
    out={}
    for k,v in pred.items():
        d=v-q["y"]
        n=d.shape[-1]
        sub=(d @ model["axes"]) @ model["axes"].T
        e=lambda x:np.sum(x*x,axis=1)/n
        out[k]=dict(rmse=float(np.sqrt(e(d)).mean()),mse=float(e(d).mean()),
                    inside=float(e(sub).mean()),outside=float(e(d-sub).mean()))
        assert abs(out[k]["mse"]-out[k]["inside"]-out[k]["outside"])<1e-12
    return out,list(q["donors"])


def dependence(donors):
    units=list(donors)
    components=[]
    for key in units:
        merged={key}
        for existing in list(components):
            if any(set(donors[k])&set(donors[key]) for k in existing):
                components.remove(existing)
                merged.update(existing)
        components.append(merged)
    return [sorted(c) for c in components]


def summarize(folds, ds):
    names=next(iter(folds.values()))
    avg={k:{m:float(np.mean([v[k][m] for v in folds.values()])) for m in names[k]} for k in names}
    clusters=dependence(ds)
    rng=np.random.default_rng(60413)
    idx=rng.integers(0,len(clusters),size=(10000,len(clusters)))
    contrasts={}
    for k in names:
        changes={g:v["open"]["rmse"]-v[k]["rmse"] for g,v in folds.items()}
        group_sums=np.array([sum(changes[i] for i in c) for c in clusters])
        group_counts=np.array([len(c) for c in clusters])
        draws=group_sums[idx].sum(1)/group_counts[idx].sum(1)
        contrasts[k]=dict(mean=float(np.mean(list(changes.values()))),wins=sum(i < -1e-12 for i in changes.values()),
                          equal=sum(abs(i)<=1e-12 for i in changes.values()),cluster_interval=np.quantile(draws,[.025,.975]).tolist())
    return dict(average=avg,open_minus=contrasts,folds=folds,clusters=clusters)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["develop","evaluate"])
    parser.add_argument("--previous",type=Path,required=True,help="Directory with old experiment.py and increment.py")
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.previous))
    from experiment import load_panel,query,score
    from increment import posterior,ridge,weights
    splitlock=args.out/"before-test.json"
    foldpath=[(key,old,args.out/key/old.name) for key in PANELS for old in sorted((args.runs/key).iterdir()) if old.is_dir()]
    assert len(foldpath)==20
    links={}
    if args.phase=="develop":
        for key,old,target in foldpath:
            develop(old,args.source/(PANELS[key]+".npz"),target)
            links[str(Path(key)/old.name).replace("\\","/")]=sha(target/"selection.json")
        write(splitlock,dict(folds=links,script=sha(Path(__file__)),protocol=sha(Path(__file__).with_name("PROTOCOL.md"))))
    else:
        lock=read(splitlock)
        assert lock["script"]==sha(Path(__file__)) and lock["protocol"]==sha(Path(__file__).with_name("PROTOCOL.md"))
        out={}
        for key in PANELS:
            folds,donors={},{}
            for k,old,target in foldpath:
                if k!=key:
                    continue
                assert sha(target/"selection.json")==lock["folds"][key+"/"+old.name]
                folds[old.name],donors[old.name]=evaluate(old,target)
            out[key]=summarize(folds,donors)
        write(args.out/"scores.json",out)
