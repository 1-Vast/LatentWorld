"""Predict observed clonal population futures on the authorized training server."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def data(path):
    with np.load(path) as d:
        rows = []
        for clone in np.unique(d["clone"]):
            ix = np.flatnonzero(d["clone"] == clone)
            if len(ix) == 3:
                ix = ix[np.argsort(d["time"][ix])]
                assert len(set(d["well"][ix])) == len(set(d["media"][ix])) == len(set(d["exp"][ix])) == 1
                rows.append(ix)
        rows = np.stack(rows)
        obs = np.c_[d["summary"][:, :7], d["value"]][rows]
        assert np.allclose(obs[:,:,:7].sum(2), 1)
        return dict(obs=obs, time=d["time"][rows], count=d["n"][rows], media=d["media"][rows[:,0]],
                    exp=d["exp"][rows[:,0]], clone=d["clone"][rows[:,0]], rows=rows)


def weights(exp):
    w = np.array([1 / np.sum(exp == v) for v in exp])
    return w / w.sum()


def ridge(x, y, w, alpha):
    mean = w @ x
    scale = np.maximum(np.sqrt(w @ (x-mean)**2), .08)
    z = (x-mean)/scale
    b = np.linalg.solve((z.T*w)@z + alpha * np.eye(z.shape[1]), (z.T*w)@(y-w@y))
    return (mean, scale, w@y, b)


def apply(model, x):
    m,s,y,b = model
    return y + (x-m)/s@b


def project(x):
    # Euclidean projection onto the composition simplex, plus the maturity support.
    v = x[:,:7]
    u = np.sort(v, axis=1)[:,::-1]
    theta = (np.cumsum(u, axis=1)-1)/np.arange(1,8)
    rho = np.sum(u>theta, axis=1)-1
    return np.c_[np.maximum(v-theta[np.arange(len(v)),rho,None], 0.), np.clip(x[:,7],0,1)]


def features(d, ids, step, x, codes):
    t = d["time"][ids]
    return np.column_stack([x,(t[:,step]-5)/4,(t[:,step+1]-t[:,step])/4,
                            d["media"][ids,None] == codes])


def score(p,y):
    return np.sqrt(((p-y)**2).mean(1))


def memory(d,tr,te,cfg,archive=False):
    rank, residual, decay, alpha, strength = cfg
    x, m, y = d["obs"][tr].transpose(1,0,2)
    w = weights(d["exp"][tr])
    codes = np.unique(d["media"][tr])
    fs = features(d,tr,0,x,codes)
    fm = features(d,tr,1,m,codes)
    trans = ridge(np.r_[fs,fm], np.r_[m-x,y-m], np.tile(w/2,2), .15)
    def advance(ids, step, state):
        h = features(d,ids,step,state,codes)
        return project(state + apply(trans,h))
    x0 = d["obs"][te,0]
    # The first step transmits a summary of the observed source, for all later calls.
    originmean = w@x
    inv = ridge(fm,x,w,.4)
    delta = y - advance(tr,1,m)
    def discount(ids):
        return np.exp(-decay*np.diff(d["time"][ids,:2]) / 4)
    source = discount(tr)*(x-originmean-residual*(apply(inv,fm)-originmean))
    cross = ((source-w@source).T*w)@(delta-w@delta)
    directions = np.linalg.svd(cross,full_matrices=False)[0][:,:rank]
    correction = ridge(source@directions,delta,w,alpha)
    def recall(ids, transmitted, current):
        f = features(d,ids,1,current,codes)
        expected = (apply(inv,f)-originmean)@directions
        return discount(ids)*(transmitted-residual*expected)
    transmitted = (x0-originmean)@directions
    result = {}
    audit_arrays = dict(axes=directions, train=tr, test=te, codes=codes, originmean=originmean)
    for identifier, fitted in (("trans",trans),("inverse",inv),("read",correction)):
        for i,v in enumerate(fitted):
            audit_arrays[f"{identifier}_{i}"]=v
    for branch,mid in (("open",advance(te,0,x0)),("updated",d["obs"][te,1])):
        ref = advance(te,1,mid)
        kept = recall(te,transmitted,mid)
        delta_self = strength*(apply(correction,kept)-apply(correction,np.zeros_like(kept)))
        result[branch] = project(ref+delta_self)
        result[branch+"/erase"] = ref
        result[branch+"/persist"] = x0 if branch=="open" else mid
        if archive:
            # Exchange the actual transmitted origin, keep recipient midpoint & protocol.
            swaps, owners = [], []
            for j,row in enumerate(te):
                other = np.flatnonzero((d["media"][te]==d["media"][row])&(d["exp"][te]==d["exp"][row])&(te!=row))
                if len(other):
                    repeated = np.full(len(other),row)
                    k = recall(repeated,transmitted[other],np.repeat(mid[j:j+1],len(other),axis=0))
                    dp = strength*(apply(correction,k)-apply(correction,np.zeros_like(k)))
                    swaps.extend(project(ref[j]+dp))
                    owners.extend([j]*len(other))
            audit_arrays[branch+"_swap"]=np.array(swaps)
            audit_arrays[branch+"_owner"]=np.asarray(owners)
            audit_arrays[branch+"_mid"]=mid
    return result,audit_arrays


def direct(d,tr,te,alpha,nonlinear):
    w = weights(d["exp"][tr])
    codes = np.unique(d["media"][tr])
    result, fitted = {}, {}
    for branch in ("open","updated"):
        def design(ids):
            x = d["obs"][ids]
            a = features(d,ids,0,x[:,0],codes)
            a = np.c_[a,np.diff(d["time"][ids])[:,1]/4]
            if branch=="updated":
                a = np.c_[a,x[:,1]]
            return np.c_[a, a**2] if nonlinear else a
        model = ridge(design(tr),d["obs"][tr,2],w,alpha)
        result[branch] = project(apply(model,design(te)))
        fitted.update({f"{branch}_{j}":v for j,v in enumerate(model)})
    return result, fitted


def distance(x,y,component):
    # Per-population difference in RNA-derived composition and maturity.
    return cdist(x[:,:7],y[:,:7],"sqeuclidean")/7 + component*cdist(x[:,7:],y[:,7:],"sqeuclidean")


def posterior(d,tr,te,cfg,direct=False):
    bandwidth,component,media_bias,obs_bw,mix = cfg
    ds = d["obs"]; w = weights(d["exp"][tr])
    mismatch = (d["media"][te,None]!=d["media"][tr]).astype(float)
    schedule = cdist(d["time"][te]/4, d["time"][tr]/4,"sqeuclidean")
    base = np.log(w)[None,:] - media_bias*mismatch-.12*schedule
    past = -distance(ds[te,0],ds[tr,0],component) / (2*bandwidth**2)
    present = -distance(ds[te,1],ds[tr,1],component) / (2*obs_bw**2)
    def normalize(a):
        v = np.exp(a-a.max(1,keepdims=True))
        return v/v.sum(1,keepdims=True)
    ref = normalize(base)
    prior = normalize(base+past)
    if direct:
        # Direct endpoint kernel conditions jointly on supplied history, with no sampled midpoint.
        updated = normalize(base+past+present)
    else:
        belief = (1-mix)*prior + mix*ref
        updated = normalize(np.log(np.maximum(belief,1.e-300))+present)
    return {"open":(1-mix)*prior + mix*ref,"updated":(1-mix)*updated+mix*ref,"common":ref}


def probability_score(p,atoms,truth):
    dist = cdist(truth,atoms)
    pair = cdist(atoms,atoms)
    energy = (p*dist).sum(1) - .5*(p*(p@pair)).sum(1)
    mat = atoms[:,7]
    crps = (p*np.abs(truth[:,7,None]-mat)).sum(1)-.5*(p*(p@np.abs(mat[:,None]-mat))).sum(1)
    order = np.argsort(mat)
    cum = np.cumsum(p[:,order],axis=1)
    lo,hi = (mat[order[np.argmax(cum>=q,axis=1)]] for q in (.1,.9))
    return dict(energy=energy,crps=crps,width=hi-lo,
                coverage=((truth[:,7]>=lo)&(truth[:,7]<=hi)).astype(float),
                point_energy=np.linalg.norm(p@atoms-truth,axis=1),rmse=score(p@atoms,truth))


def cv_splits(d,dev):
    fold = np.full(len(d["exp"]),-1)
    for exp in np.unique(d["exp"][dev]):
        ids = dev[d["exp"][dev]==exp]
        order = sorted(ids,key=lambda j:hashlib.sha256(d["clone"][j].encode()).hexdigest())
        fold[order] = np.arange(len(order)) % 4
    return [(dev[fold[dev]!=i],dev[fold[dev]==i]) for i in range(4)]


MEM = [
    ("记忆秩",0,[1,2,4,8]), ("去除当前可解释的起点成分",1,[.25,.5,.75,1.]),
    ("按真实间隔衰减",2,[.15,.35,.7,1.4]), ("修正岭强度",3,[.03,.1,.6,2.]),
    ("记忆增量权重",4,[0.,.25,.5,.75])]
PBS = [
    ("起点邻域宽度",0,[.08,.16,.32,.64]), ("成熟度在距离中的权重",1,[0.,.25,2.,4.]),
    ("介质匹配惩罚",2,[0.,.5,2.,4.]), ("中态更新观测宽度",3,[.06,.12,.25,.5]),
    ("向共同分布收缩",4,[.05,.15,.35,.65])]


def run(path,out):
    out.mkdir(exist_ok=True,parents=True)
    d = data(path)
    dev = np.flatnonzero(d["exp"]!="6")
    test = np.flatnonzero(d["exp"]=="6")
    assert set(d["exp"][dev])=={"4","5"} and (len(dev),len(test))==(91,94)
    folds = cv_splits(d,dev)
    results, ledger, archive = {},[],dict(truth=d["obs"][test,2],test=test,train=dev)
    for route, initial, grid, offset in (("FSRS",(1,0.,0.,.25,1.),MEM,61),("PBS",(.24,1.,1.,.2,0.),PBS,81)):
        def evaluate(cfg,direct_arm):
            losses = []
            for tr,te in folds:
                labels = d["obs"][te,2]
                if route=="FSRS":
                    pred = direct(d,tr,te,*cfg)[0] if direct_arm else memory(d,tr,te,cfg)[0]
                    vals = [score(pred[k],labels) for k in ("open","updated")]
                else:
                    pred = posterior(d,tr,te,cfg,direct_arm)
                    vals = [probability_score(pred[k],d["obs"][tr,2],labels)["energy"] for k in ("open","updated")]
                losses.append((te,np.stack(vals,axis=1)))
            order = np.concatenate([a for a,b in losses])
            v = np.concatenate([b for a,b in losses])
            return (weights(d["exp"][order])@v).tolist()
        winner = initial
        best = np.mean(evaluate(initial,False))
        dr_grid = [(float(a),power) for power in (False,True) for a in np.geomspace(.015,5,10)]
        direct_winner, direct_best = None,float("inf")
        for group,(label,field,values) in enumerate(grid):
            parent = winner
            for k,val in enumerate(values):
                number = offset+group*4+k
                cfg = list(parent)
                cfg[field]=val
                cfg = tuple(cfg)
                errs = evaluate(cfg,False)
                accepted = np.mean(errs)<best-1.e-12
                if accepted:
                    best,winner = np.mean(errs),cfg
                if route=="FSRS":
                    dr = dr_grid[number-offset]
                else:
                    # Same 20 likelihood and distance configurations for the unrolled and direct heads.
                    dr = cfg
                ds = evaluate(dr,True)
                if np.mean(ds)<direct_best:
                    direct_best,direct_winner = np.mean(ds),dr
                ledger.append(dict(round=number,route=route,change=f"{label} = {val}",parent=parent,
                    candidate=cfg,development=dict(open=errs[0],updated=errs[1],direct_open=ds[0],direct_updated=ds[1]),
                    decision="保留" if accepted else "未替换开发最优",incumbent=winner,direct_candidate=dr))
        info = dict(frozen=winner,direct_frozen=direct_winner,dev=float(best),test={})
        truth=d["obs"][test,2]
        if route=="FSRS":
            pred,extra = memory(d,dev,test,winner,archive=True)
            extra.update({f"copy_{k}":v for k,v in memory(d,dev,test,(8,0.,0.,.25,1.))[0].items()})
            for branch in ("open","updated"):
                owner=extra[branch+"_owner"]
                hit=np.unique(owner)
                ind=score(extra[branch+"_swap"],truth[owner])
                info["test"][branch+"_swap"]=float(np.mean([ind[owner==j].mean() for j in hit]))
                info["test"][branch+"_own_matched"]=float(score(pred[branch][hit],truth[hit]).mean())
                info["test"][branch+"_copy"]=float(score(extra["copy_"+branch],truth).mean())
                info["test"]["matched_wells"]=len(hit)
            direct_pred, direct_weights = direct(d,dev,test,*direct_winner)
            pred.update({"direct/"+k:v for k,v in direct_pred.items()})
            archive.update({"direct_weight_"+k:v for k,v in direct_weights.items()})
            for k,v in pred.items():
                info["test"][k]=float(score(v,truth).mean());archive[route+k]=v
            for k,v in extra.items():
                archive[route+k]=v
        else:
            atom=d["obs"][dev,2];archive["PBSatoms"]=atom
            pred=posterior(d,dev,test,winner)
            pred.update({"direct/"+k:v for k,v in posterior(d,dev,test,direct_winner,True).items()})
            for k,p in pred.items():
                info["test"][k]={n:float(z.mean()) for n,z in probability_score(p,atom,truth).items()}
                archive["PBS"+k]=p
            # Product of maturity and composition marginals. Common random numbers allow a paired MC comparison.
            rng=np.random.default_rng(40619)
            for branch in ("open","updated"):
                p=pred[branch]
                us=rng.random((len(test),4,2048)); cumulative=p.cumsum(1);cumulative[:,-1]=1.
                pair=np.stack([np.searchsorted(cumulative[i],us[i]) for i in range(len(test))])
                a,b,c,e=(atom[pair[:,k]] for k in range(4))
                def energy_mc(l,r):
                    return np.mean(np.linalg.norm(l-truth[:,None,:],axis=2)-.5*np.linalg.norm(l-r,axis=2),axis=1)
                joint=energy_mc(a,b)
                product=energy_mc(np.concatenate([a[:,:,:7],c[:,:,7:]],axis=2),np.concatenate([b[:,:,:7],e[:,:,7:]],axis=2))
                info["test"][branch+"/product_minus_joint"]=float((product-joint).mean())
                archive["PBS"+branch+"_product_gap"]=product-joint
        results[route]=info
    (out/"ledger.json").write_text(json.dumps(ledger,indent=1,ensure_ascii=False))
    (out/"summary.json").write_text(json.dumps(results,indent=1,ensure_ascii=False))
    np.savez_compressed(out/"predictions_and_weights.npz",**archive)
    print(json.dumps(results,ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.data,a.out)
