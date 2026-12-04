"""Measured-midpoint filtering in a dictionary of cross-fitted future tests."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist


DATA = Path("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI/data")
LARRY = Path("/root/autodl-tmp/lcw_nativebranch_20261204.ep0kPF/cells.npz")
DIRECT = [(kernel, alpha) for kernel in ("linear", "rbf")
          for alpha in (.003, .03, .1, .3, 1., 10.)]
FILTER = [(rank, bandwidth, power) for rank in (1, 3)
          for bandwidth in (.25, 1., 4.) for power in (0., 1.)]


def inputs(study):
    if study == "larry":
        d = np.load(LARRY)
        mask = (d["count"] > 0).all(1)
        full, fold, groups = d["target"][mask], d["fold"][mask], d["ids"][mask]
        rows = np.arange(len(full))
        splits = [(rows[(fold != i) & (fold != (i+1) % 5)],
                   rows[fold == (i+1) % 5], rows[fold == i]) for i in range(5)]
        x = full[:, 0]
        m = full[:, 1:3].reshape(len(full), -1)
        y = full[:, 3] - full[:, 4]
        return x, m, y, groups, groups, splits
    d = np.load(DATA / (study + ".npz"))
    splits = [tuple(d[f"{name}_{i}"] for name in ("train", "val", "test"))
              for i in range(5)]
    return (*d["full"].transpose(1, 0, 2), d["culture"], d["donor"], splits)


def source_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse]
    return w / w.sum()


def score(y, p, groups):
    sq = ((y - p)**2).mean(axis=1)
    return np.array([np.sqrt(sq[groups == group].mean()) for group in np.unique(groups)])


class Ridge:
    def __init__(self, x, y, w, conf=("linear", .3)):
        self.kernel, alpha = conf
        self.xbar, self.ybar = w @ x, w @ y
        sd = np.sqrt(w @ ((x - self.xbar)**2)).clip(.03)
        self.scale = sd * np.sqrt(x.shape[1])
        self.z = (x - self.xbar) / self.scale
        self.dist = np.median(cdist(self.z, self.z, "sqeuclidean")).clip(1e-8)
        gram = self.matrix(self.z)
        self.mean_k = w @ gram
        self.w = w
        center = gram - self.mean_k[None, :] - self.mean_k[:, None] + self.mean_k @ w
        regularizer = max((w @ np.diag(center)) * alpha, 1e-8)
        self.dual = np.linalg.solve(center + np.diag(regularizer / (w*len(w))), y-self.ybar)

    def matrix(self, z):
        if self.kernel == "linear":
            return z @ self.z.T
        return np.exp(-cdist(z, self.z, "sqeuclidean") / self.dist)

    def __call__(self, x):
        k = self.matrix((x - self.xbar)/self.scale)
        centered = k - self.mean_k[None, :] - (k @ self.w)[:, None] + self.mean_k @ self.w
        return self.ybar + centered @ self.dual


def train_prior(x, m, y, groups, donors, ids):
    w = source_weights(groups[ids])
    origin_m, origin_y = Ridge(x[ids], m[ids], w), Ridge(x[ids], y[ids], w)
    e, r = np.empty_like(m[ids]), np.empty_like(y[ids])
    for group in np.unique(groups[ids]):
        take = groups[ids] == group
        keep = (~take) & ~np.isin(donors[ids], donors[ids][take])
        assert keep.any()
        iw = source_weights(groups[ids][keep])
        for target, residual in ((m, e), (y, r)):
            fit = Ridge(x[ids][keep], target[ids][keep], iw)
            residual[take] = target[ids][take] - fit(x[ids][take])
    return origin_m, origin_y, e, r, w


class Dictionary:
    def __init__(self, x, e, r, w, rank):
        self.w, self.r = w, r
        self.xscale = np.sqrt(w @ ((x - w@x)**2)).clip(.03)
        self.x = x/self.xscale
        self.xwidth = np.median(cdist(self.x, self.x, "sqeuclidean")).clip(1e-10)
        _, _, vt = np.linalg.svd(np.sqrt(w[:, None]) * (r - w@r), full_matrices=False)
        self.basis = vt[:rank]
        test = r @ self.basis.T
        self.measure = Ridge(e, test, w)
        self.centers = self.measure(e)
        self.sigma2 = np.median(cdist(self.centers,self.centers,"sqeuclidean")).clip(1e-8)/rank

    def read(self, x, e, bandwidth, power, controls=False):
        q = self.measure(e)
        dx = cdist(x/self.xscale, self.x, "sqeuclidean") / self.xwidth
        prior = softmax(np.log(self.w) - power*dx, axis=1)
        likelihood = -cdist(q, self.centers, "sqeuclidean") / (2*bandwidth*self.sigma2)
        post = softmax(np.log(prior)+likelihood, axis=1)
        update = (post-prior)@self.r
        if not controls:
            return update
        simple = (q-prior@self.centers)@self.basis
        shuffle = (post-prior)@np.roll(self.r,1,axis=0)
        return dict(filter=update, lowrank=simple, shuffle=shuffle, unc=post@self.r,
                    prior=prior, posterior=post)


def selector(preds, y, groups):
    return min(preds, key=lambda k: score(y, preds[k], groups).mean())


def run_fold(study, source, fold, poison=False):
    x, m, y, groups, donors, splits = source
    train, val, test = splits[fold]
    if poison:
        y = y.copy()
        y[test] = 9999
    assert not np.isin(groups[train], groups[test]).any()
    assert not np.isin(donors[train], donors[test]).any()
    assert not np.isin(groups[val], groups[test]).any()
    assert not np.isin(donors[val], donors[test]).any()
    m0, base, e, r, w = train_prior(x,m,y,groups,donors,train)
    ref, near = base(x[test]), m0(x[test])
    measurements = m[test] - near
    idx = {}; out = {"anchor":ref, "common":np.tile(w@y[train], (len(test),1))}
    for name, data in (("history_direct", x), ("mid_direct", m),
                       ("joint_direct", np.column_stack([x,m]))):
        fits = {c:Ridge(data[train],y[train],w,c) for c in DIRECT}
        choice = selector({c:f(data[val]) for c,f in fits.items()},y[val],groups[val])
        out[name] = fits[choice](data[test])
        idx[name] = choice
    residual_fits = {c:Ridge(e,r,w,c) for c in DIRECT}
    choice = selector({c:base(x[val])+f(m[val]-m0(x[val])) for c,f in residual_fits.items()},
                      y[val],groups[val])
    out["residual_direct"] = ref+residual_fits[choice](measurements)
    idx["residual_direct"] = choice
    ds = {rnk:Dictionary(x[train],e,r,w,rnk) for rnk in (1,3)}
    candidate, lowrank = {}, {}
    for c in FILTER:
        rank, bw, power = c
        a = ds[rank].read(x[val],m[val]-m0(x[val]),bw,power,True)
        candidate[c] = base(x[val]) + a["filter"]
        lowrank[c] = base(x[val]) + a["lowrank"]
    choice = selector(candidate, y[val], groups[val])
    rank,bw,power = choice; idx["filter"] = choice
    f=ds[rank]; result=f.read(x[test],measurements,bw,power,True)
    for name in ("filter","shuffle","unc"):
        out[name]=ref+result[name]
    lrank,lbw,lpow=selector(lowrank,y[val],groups[val]);idx["lowrank"]=(lrank,lbw,lpow)
    out["lowrank"]=ref+ds[lrank].read(x[test],measurements,lbw,lpow,True)["lowrank"]
    # Only swap among sources available to the same fitted model and same protocol.
    # In development studies identical cultures may contain a (small) number of donors.
    swap_rows,swap_origin=[],[]
    for i in range(len(test)):
        legal=np.flatnonzero(np.arange(len(test))!=i)
        if study!="larry":
            legal=legal[groups[test][legal]==groups[test][i]]
        if len(legal):
            alt=f.read(np.repeat(x[test][i:i+1],len(legal),axis=0),measurements[legal],bw,power)
            swap_rows.extend(ref[i]+alt);swap_origin.extend([i]*len(legal))
    # Conditioning on an imagined point at the predicted mean is an analysis of
    # nonlinearity, never interpreted as a new independent observation.
    weights=dict(innovation=e,endpoint_residual=r,world_basis=f.basis,
                 prototypes=f.centers,kernel_width=f.sigma2,sample_weights=w,
                 prior=result["prior"],posterior=result["posterior"],
                 train=train,val=val,test=test,origin_features=x[train],
                 xscale=f.xscale,xwidth=f.xwidth,rank=rank,bw=bw,power=power,
                 decoder_ref=ref,eval_x=x[test],eval_mid=m[test],eval_m0=near)
    for prefix,model in (("prior_m",m0),("prior_y",base),("test_map",f.measure)):
        for name in ("z","scale","dual","dist","xbar","ybar","mean_k","w"):
            weights[prefix+"_"+name]=getattr(model,name)
    sw=dict(values=np.asarray(swap_rows),index=np.array(swap_origin,int))
    return out, sw, weights, idx


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    result={}
    for study in ("larry","cuomo","jerber"):
        data=inputs(study)
        x,m,y,groups,_,splits=data
        predictions={};sse=[];chosen=[]
        for fold,(_,_,test) in enumerate(splits):
            out,sw,weights,idx=run_fold(study,data,fold)
            chosen.append(idx)
            for name,p in out.items():
                predictions.setdefault(name,np.zeros_like(y))[test]=p
            for i in np.unique(sw["index"]):
                sq=((sw["values"][sw["index"]==i]-y[test[i]])**2).mean()
                sse.append((test[i],sq))
            np.savez_compressed(dest/f"{study}-state-{fold}.npz",**weights)
            np.savez_compressed(dest/f"{study}-swap-{fold}.npz",**sw)
        shrows=np.array([i for i,v in sse],int);shsq=np.array([v for i,v in sse])
        metrics={k:score(y,p,groups) for k,p in predictions.items()}
        swap_groups=groups[shrows]
        swap=np.array([np.sqrt(shsq[swap_groups==g].mean()) for g in np.unique(swap_groups)])
        own=score(y[shrows],predictions["filter"][shrows],swap_groups)
        rng=np.random.default_rng(511)
        report={k:float(v.mean()) for k,v in metrics.items()}
        intervals={}
        for k,v in metrics.items():
            diff=metrics["filter"]-v
            samples=rng.choice(diff,(10000,len(diff)),replace=True).mean(1)
            intervals[k]=[float((diff<0).sum()),*np.quantile(samples,[.025,.975]).tolist()]
        np.savez_compressed(dest/f"{study}-predictions.npz",**predictions)
        result[study]=dict(histories=len(y),evaluated_groups=len(np.unique(groups)),scores=report,
             matched_swaps=dict(groups=len(own),histories=len(shrows),
               possible_switches=int(sum(len(np.load(dest/f"{study}-swap-{fold}.npz")["index"])
                                         for fold in range(5))),own=own.mean(),swap=swap.mean(),
               own_wins=int((own<swap).sum())),
             group_rmse={k:v.tolist() for k,v in metrics.items()}, selections=chosen,
             paired_filter_minus_comparator=intervals)
    (dest/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
