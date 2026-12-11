"""Two 24-hour transitions of a four-bin population RNA state in held-out Cuomo cultures."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


CDF = np.triu(np.ones((4, 4)))[:, :3]
GRID = (0., .001, .01, .1, 1.)


def balance(pool, donor):
    w = np.empty(len(pool))
    for g in np.unique(pool):
        us = np.unique(donor[pool == g])
        for u in us:
            use = (pool == g) & (donor == u)
            w[use] = 1 / (len(np.unique(pool))*len(us)*use.sum())
    return w


def read_panel(path):
    with np.load(path, allow_pickle=False) as f:
        study, t, h = f["background_id"], f["source_time_hours"], f["elapsed_hours"]
        group, role, traj = (f[k] for k in ("group_id", "split", "trajectory_id"))
        donor, target_donor = f["source_canonical_donor_id"], f["target_canonical_donor_id"]
        sid, tid = f["source_id"], f["target_id"]
        use = (study == "Cuomo") & (h == 24) & np.isin(t, [24,48])
        if f["event"][use].any() or f["active"][use].any():
            raise ValueError("Archive includes explicit actions on the selected natural edges")
        pairs = []
        for k in np.unique(traj[use]):
            rows = np.flatnonzero(use & (traj == k))
            rows = rows[np.argsort(t[rows])]
            if len(rows) == 1:
                continue
            if len(rows) != 2:
                raise ValueError("Ambiguous trajectory")
            i,j = rows
            assert (t[i],t[j]) == (24,48) and tid[i] == sid[j]
            assert role[i] == role[j] and group[i] == group[j]
            assert donor[i] == donor[j] == target_donor[i] == target_donor[j]
            pairs.append((i,j))
        i,j = np.asarray(pairs).T
        groups, ds, roles = group[i], donor[i], role[i]
        for a,b in combinations(("train","val","test"), 2):
            assert not set(groups[roles==a]) & set(groups[roles==b])
            assert not set(ds[roles==a]) & set(ds[roles==b])
        assert [np.sum(roles==r) for r in ("train","val","test")] == [38,12,18]
        seen = roles == "train"
        so, to = f["source_observed"], f["target_observed"]
        axes = np.flatnonzero((so[i[seen]] & so[j[seen]] & to[j[seen]]).all(0))
        if not (so[i][:,axes] & so[j][:,axes] & to[j][:,axes]).all():
            raise ValueError("Training axes have missing held measurements")
        sv, tv = f["source_valid"], f["target_valid"]
        src = f["source_x"]
        x0 = [src[k,sv[k]][:,axes] for k in i]
        x1 = [src[k,sv[k]][:,axes] for k in j]
        del src
        tgt = f["target_x"]
        x2 = [tgt[k,tv[k]][:,axes] for k in j]
        for k, middle in zip(i, x1):
            if not np.array_equal(tgt[k,tv[k]][:,axes], middle):
                raise ValueError("The first endpoint and second source have different physical draws")
        meta = dict(group=groups, donor=ds, split=roles, trajectory=traj[i], edges=np.column_stack((i,j)),
                    population=np.column_stack((sid[i],sid[j],tid[j])), axes=axes, genes=f["feature_names"][axes])
    return meta, (x0,x1,x2)


def histograms(meta, cells):
    train = np.flatnonzero(meta["split"] == "train")
    w = balance(meta["group"][train], meta["donor"][train])
    stage_means = [w @ np.stack([day[i].mean(0, dtype=float) for i in train]) for day in cells]
    axis = stage_means[2] - stage_means[0]
    if np.linalg.norm(axis) == 0:
        raise ValueError("No training endpoint contrast")
    axis /= np.linalg.norm(axis)
    scalar = [[day[i] @ axis for i in range(len(day))] for day in cells]
    v = np.concatenate([day[i] for day in scalar for i in train])
    mass = np.concatenate([np.full(len(day[i]), wi/(3*len(day[i]))) for day in scalar
                           for i,wi in zip(train,w)])
    order = np.argsort(v, kind="stable")
    cumul = np.cumsum(mass[order])
    cuts = v[order[np.searchsorted(cumul, cumul[-1]*np.array([.25,.5,.75]))]]
    if len(np.unique(cuts)) != 3:
        raise ValueError("Non-distinct quartiles in training cuts")
    counts = np.stack([[np.bincount(np.searchsorted(cuts,s,side="left"),minlength=4) for s in day]
                       for day in scalar], axis=1)
    return counts / counts.sum(-1,keepdims=True), counts, axis, cuts


def stochastic(x, y, w, penalty):
    eye = np.eye(4)
    def objective(v):
        k = v.reshape(4,4)
        e = (x @ k - y) @ CDF
        loss = w @ (e*e).mean(1) + penalty*np.sum((k-eye)**2)/4
        grad = 2*x.T @ (w[:,None]*e) @ CDF.T/3 + penalty*(k-eye)/2
        return loss, grad.ravel()
    def constraints(v):
        return -np.diff(v.reshape(4,4) @ CDF, axis=0).ravel()
    ident = np.eye(16)
    jac = np.stack([constraints(v) for v in ident], axis=1)
    sol = minimize(objective, (.5*eye+.125).ravel(), jac=True, method="SLSQP",
                   bounds=[(0,1)]*16, constraints=[
                       dict(type="eq",fun=lambda v:v.reshape(4,4).sum(1)-1,
                            jac=lambda v:np.repeat(eye,4,axis=1)),
                       dict(type="ineq",fun=constraints,jac=lambda v:jac)],
                   options=dict(ftol=1e-12,maxiter=2000))
    if not sol.success:
        raise ValueError(f"Markov fit failed: {sol.message}")
    k = np.clip(sol.x.reshape(4,4),0,1)
    k /= k.sum(1,keepdims=True)
    assert np.min(constraints(k.ravel())) > -1e-7
    return k


def simplex(x):
    order = np.sort(x,axis=1)[:,::-1]
    cut = (np.cumsum(order,axis=1)-1)/np.arange(1,5)
    keep = (order>cut).sum(1)-1
    return np.maximum(x-cut[np.arange(len(x)),keep,None],0.)


def direct(x, y, train, w, kind, penalty):
    ref = x[train]
    center = w @ ref
    scale = np.sqrt(w @ (ref-center)**2)
    z = (x-center)/np.where(scale>1e-8,scale,1.)
    zt = z[train]
    sq = np.mean((z[:,None]-zt[None,:])**2,axis=-1)
    positive = sq[train][sq[train] > 0]
    width2 = np.median(positive) if len(positive) else 1.
    k = z @ zt.T / z.shape[1] if kind == "ridge" else np.exp(-sq/(2*width2))
    # Weighted residual loss with an unpenalised constant.
    n = len(w)
    gram = np.block([[k[train]+np.diag(penalty/w),np.ones((n,1))],
                     [np.ones((1,n)),np.zeros((1,1))]])
    coef = np.linalg.solve(gram, np.vstack((y[train],np.zeros(4))))
    return simplex(k @ coef[:-1]+coef[-1]), dict(center=center,scale=scale,z_train=zt,
            width2=width2,coef=coef,kind=kind,penalty=penalty)


def losses(p, y):
    return np.mean(((p-y) @ CDF)**2, axis=1)


def summary(p, y, group, donor):
    w = balance(group, donor)
    e = losses(p,y)
    obs = y @ CDF
    sampling_term = np.mean(obs*(1-obs), axis=1)
    centered, by_group = [], {}
    for g in np.unique(group):
        keep = group == g
        wg = w[keep]/w[keep].sum()
        by_group[str(g)] = float(np.sqrt(wg @ e[keep]))
        if len(np.unique(donor[keep])) >= 2:
            centered.append(wg @ losses(p[keep]-wg@p[keep],y[keep]-wg@y[keep]))
    return dict(cdf_rmse=float(np.sqrt(w @ e)), cell_ranked_probability_score=float(w@(e+sampling_term)),
                endpoint_sampling_term=float(w@sampling_term), by_pool=by_group,
                by_donor={str(u):float(np.sqrt(np.mean(e[donor==u]))) for u in np.unique(donor)},
                within_pool_centered_rmse=float(np.sqrt(np.mean(centered))) if centered else None)


def main(edges, out):
    meta, cells = read_panel(edges)
    p, counts, axis, cuts = histograms(meta, cells)
    del cells
    src, mid, end = p.transpose(1,0,2)
    roles, groups, donors = (meta[k] for k in ("split","group","donor"))
    tr, va = (roles == k for k in ("train","val"))
    wt = balance(groups[tr], donors[tr])
    wv = balance(groups[va], donors[va])
    def development(pred):
        return float(wv @ losses(pred[va],end[va]))
    selected, weights, preds = {}, {}, {}
    for method in ("shared24","stage24","direct48_kernel"):
        candidates = []
        for penalty in GRID:
            if method == "shared24":
                k = stochastic(np.vstack((src[tr],mid[tr])), np.vstack((mid[tr],end[tr])),
                               np.tile(wt/2,2),penalty)
                ks = [k,k]
            elif method == "stage24":
                ks = [stochastic(a[tr],b[tr],wt,penalty) for a,b in ((src,mid),(mid,end))]
            else:
                ks = [stochastic(src[tr],end[tr],wt,penalty)]
            forecast = src.copy()
            for k in ks:
                forecast = forecast @ k
            candidates.append((development(forecast),penalty,ks,forecast))
        loss, penalty, ks, forecast = min(candidates,key=lambda c:c[0])
        selected[method] = dict(penalty=penalty, validation_cdf_mse=loss)
        weights[method] = np.stack(ks)
        preds[method] = forecast
        if method == "shared24":
            k = ks[0]
            predicted_mid = src @ k
            preds["restart"] = mid @ k
            n = counts[:,1].sum(1,keepdims=True)
            updated_mid = (16*predicted_mid+n*mid)/(16+n)
            preds["update16"] = updated_mid @ k
            preds["skip_first"] = src @ k
            np.testing.assert_allclose(forecast, src @ (k @ k), atol=1e-12)
    for name, inputs in (("direct_open",src),("direct_observed",np.hstack((src,mid)))):
        best = None
        for kind in ("ridge","rbf"):
            for penalty in GRID[1:]+(10.,):
                forecast, pars = direct(inputs,end,tr,wt,kind,penalty)
                loss = development(forecast)
                if best is None or loss < best[0]:
                    best = loss, pars, forecast
        loss, pars, preds[name] = best
        selected[name] = dict(kind=pars["kind"],penalty=pars["penalty"],validation_cdf_mse=loss)
        weights.update({name+"_"+k:v for k,v in pars.items()})
    preds["hold_source"], preds["hold_mid"] = src, mid
    preds["stage_mean"] = np.broadcast_to(wt @ end[tr],end.shape)
    report = dict(selected=selected,splits={},midpoint={},scores={})
    for role in ("train","val","test"):
        mask = roles==role
        n = counts[mask].sum(2)
        report["splits"][role] = dict(trajectories=int(mask.sum()),donors=len(np.unique(donors[mask])),
                                     pools=len(np.unique(groups[mask])),cells_by_day=n.sum(0).tolist(),
                                     min_median_max_cells_per_population=[int(n.min()),float(np.median(n)),int(n.max())])
        report["midpoint"][role] = {name:summary(value[mask],mid[mask],groups[mask],donors[mask])
            for name,value in (("shared24",predicted_mid),("hold_source",src))}
        report["scores"][role] = {}
        for name,forecast in preds.items():
            assert np.isfinite(forecast).all() and forecast.min() >= -1e-9
            np.testing.assert_allclose(forecast.sum(1),1,atol=2e-8)
            report["scores"][role][name] = summary(forecast[mask],end[mask],groups[mask],donors[mask])
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"weights.npz",axis=axis,cuts=cuts,genes=meta["genes"],train_rows=np.flatnonzero(tr),
                        val_rows=np.flatnonzero(va),train_weight=wt,**weights)
    np.savez_compressed(out/"predictions.npz",**meta,counts=counts,observed=p,predicted_mid=predicted_mid,
                        updated_mid=updated_mid,**preds)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    main(args.edges,args.out)
