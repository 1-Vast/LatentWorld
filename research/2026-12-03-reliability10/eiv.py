"""Train-only matched errors-in-variables ridge controls for direct and two-step forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np


ZERO = [(0., float(lam)) for lam in np.geomspace(.02, 20., 10)]
EIV = [(gain, float(lam)) for gain in (.25, .75) for lam in np.geomspace(.02, 20., 5)]


def weights(groups):
    w = np.array([1/np.sum(groups == g) for g in groups])
    return w / w.sum()


def clock(x, initial):
    """StageClock and clock_cov=0 start probabilities refit on each inner training fold."""
    ref = x.mean(0)
    scale = x.reshape(-1, x.shape[-1]).std(0).clip(.05)
    error = np.mean(((x-ref)/scale)**2, axis=2)
    temp = max(.01, .025*np.mean(((ref[-1]-ref[0])/scale)**2), .25*np.median(error))
    logp = -np.mean(((initial[:,None]-ref[None,:-2])/scale)**2, axis=-1)/(2*temp)
    p = np.exp(logp-logp.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def statistics(x, dr, groups):
    """Estimate stage-centered input error from replicate covariances in normalized RNA space."""
    n, steps, dim = x.shape
    w = weights(groups)
    ref = np.einsum("n,ntg->tg", w, x)
    z = x-ref
    present = np.isfinite(dr).all(-1)
    count = present.sum(2)
    if (count < 1).any() or not (count >= 2).any():
        raise ValueError("Insufficient replicate measurements in training fold")
    diff = np.where(present[...,None], dr, 0.)
    # The differential of row-wise z-scoring removes the constant and radial components.
    diff -= diff.mean(axis=-1, keepdims=True)
    diff -= x[:,:,None] * np.mean(diff*x[:,:,None], axis=-1, keepdims=True)
    replicate_cov = np.einsum("ntkg,ntkh->ntgh", diff, diff, optimize=True)
    replicate_cov /= np.maximum(count-1, 1)[:,:,None,None]
    measured = count >= 2
    observed_weights = w[:,None] * measured
    global_prior = np.einsum("nt,ntgh->gh", observed_weights, replicate_cov) / observed_weights.sum()
    for t in range(steps):
        wt = observed_weights[:,t]
        prior = (np.einsum("n,ngh->gh", wt, replicate_cov[:,t]) / wt.sum()
                 if wt.sum() else global_prior)
        replicate_cov[~measured[:,t], t] = prior
    noise_of_mean = replicate_cov/count[:,:,None,None]
    # For independent errors in row means, subtracting an estimated stage mean
    # gives sum_i w_i (1-w_i) Var(error_i) instead of sum_i w_i Var(error_i).
    stage_noise = np.einsum("n,ntgh->tgh", w*(1-w), noise_of_mean)
    moments = {}
    for horizon in (1,2):
        xx = z[:,:-horizon].reshape(-1,dim)
        yy = z[:,horizon:].reshape(-1,dim)
        iw = np.repeat(w/(steps-horizon), steps-horizon)
        moments[horizon] = (xx.T@(iw[:,None]*xx), xx.T@(iw[:,None]*yy),
                            stage_noise[:-horizon].mean(0))
    return ref, moments, dict(histories=n, groups=len(set(groups)), replicate_measurements=count.tolist(),
                              measured_per_time=measured.sum(0).tolist())


def ridge(moments, gain, penalty):
    cov, cross, noise = moments
    # Cap total subtraction at 80% of observed trace, then project onto the PSD cone.
    trace = max(float(np.trace(cov)), 1e-12)
    factor = min(gain, .8*trace / max(float(np.trace(noise)), 1e-12))
    eig, axes = np.linalg.eigh(cov-factor*noise)
    reg = max(1e-12, penalty*trace/len(cov))
    transform = axes @ ((axes.T@cross)/(eig.clip(0.,None)[:,None]+reg))
    return transform, dict(effective_gain=float(factor), negative_eigenvalues=int((eig < -1e-10).sum()),
                           noise_to_observed_trace=float(np.trace(noise)/trace),
                           observed_rank=int(np.linalg.matrix_rank(cov)), ridge_diagonal=reg)


def predict(ref, origin, p, transform, route):
    residual = (origin[:,None]-ref[None,:-2])@transform
    if route == "open":
        residual = residual@transform
    return np.einsum("ns,nsg->ng", p, ref[None,2:]+residual)


def tune(x, dr, groups):
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError("Fewer than three training groups for inner leave-one-group-out selection")
    records = {}
    for group in unique:
        tr = groups != group
        ref, moments, _ = statistics(x[tr], dr[tr], groups[tr])
        origin = x[~tr,:-2].reshape(-1,x.shape[-1])
        target = x[~tr,2:].reshape(origin.shape)
        p = clock(x[tr],origin)
        for route, horizon in (("open",1),("direct",2)):
            for arm, candidates in (("zero",ZERO),("eiv",EIV)):
                err = []
                for gain, penalty in candidates:
                    mat, _ = ridge(moments[horizon], gain, penalty)
                    pred = predict(ref,origin,p,mat,route)
                    err.append(float(np.sqrt(np.mean((pred-target)**2,axis=1)).mean()))
                records.setdefault(route+"_"+arm, {})[str(group)] = err
    best = {}
    for name, group_scores in records.items():
        candidates = EIV if name.endswith("_eiv") else ZERO
        best[name] = candidates[int(np.argmin(np.mean(list(group_scores.values()),axis=0)))]
    return best, records


def differences(metrics):
    output = {}
    for a, b in (("open_eiv","open_zero"),("direct_eiv","direct_zero"),("open_eiv","open_same_penalty_zero"),
                 ("direct_eiv","direct_same_penalty_zero"),("open_eiv","direct_eiv"),("open_zero","direct_zero")):
        keys = sorted(metrics[a])
        d = np.array([metrics[a][k]-metrics[b][k] for k in keys])
        rng = np.random.default_rng(610)
        ci = np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975]).tolist() if len(d)>1 else None
        output[a+"_minus_"+b] = dict(mean=float(d.mean()), groups=len(d), wins=int((d<0).sum()),
                                    by_group=dict(zip(keys,d.tolist())), bootstrap_95=ci)
    return output


def evaluate(folder, panel):
    freeze = json.loads((folder/"freeze.json").read_bytes())
    allgenes = panel["genes"].tolist()
    cols = [allgenes.index(g) for g in freeze["features"]]
    ids = panel["ids"]
    train = np.isin(ids, freeze["roles"]["train"])
    groups = panel.get("culture_ids", panel["groups"])[train]
    raw = panel["x"][train][:,:,cols].astype(float)
    reps = panel["rep"][train][:,:,:,cols].astype(float)
    sd = raw.std(-1,keepdims=True).clip(1e-8)
    x = (raw-raw.mean(-1,keepdims=True))/sd
    dr = (reps-raw[:,:,None])/sd[:,:,None]
    best, validation = tune(x,dr,groups)
    ref, moments, coverage = statistics(x,dr,groups)
    with np.load(folder/"base.npz") as base:
        np.testing.assert_allclose(ref,base["reference"], atol=1e-10)
    # At prediction time use the exact same posterior as the two frozen comparison routes.
    with np.load(folder/"results.npz") as test:
        origin,p = test["x0"],test["p"]
        np.testing.assert_allclose(clock(x,origin),p,atol=2e-10,rtol=2e-9)
        np.testing.assert_array_equal(test["genes"],freeze["features"])
        preds, diagnostics = {}, {}
        for route, horizon in (("open",1),("direct",2)):
            params = {"zero":best[route+"_zero"], "eiv":best[route+"_eiv"],
                      "same_penalty_zero":(0.,best[route+"_eiv"][1])}
            for arm, (gain, penalty) in params.items():
                name = route+"_"+arm
                mat, diagnostics[name] = ridge(moments[horizon],gain,penalty)
                preds[name] = predict(ref,origin,p,mat,route)
        truth, group = test["y"],test["groups"]
        records = {"ids":test["ids"].tolist(), "stage":test["stage"].tolist(), "groups":group.tolist()}
    metrics = {}
    for name, pred in preds.items():
        err = np.sqrt(np.mean((pred-truth)**2,axis=1))
        records[name] = err.tolist()
        metrics[name] = {str(g):float(err[group == g].mean()) for g in np.unique(group)}
    return dict(selected=best, inner_group_errors=validation, training=coverage, covariance=diagnostics,
                by_group_rmse=metrics, queries=records), metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("run","input-root","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    args = ap.parse_args()
    report = dict(zero_grid=ZERO, eiv_grid=EIV, folds={}, studies={},
                  method="Full 64-dimensional group-centered ridge. Candidate selection by macro 48h RMSE in training-only inner group holdout. Input-error covariance estimated from physical repeats, corrected in the tangent space of within-sample gene standardization. Singletons borrow same-stage training covariance. Trace-bounded subtraction, eigenvalue clipping and ridge. Assumes independent measurement error across times. Shared library/batch covariance across different donor rows is not identified.")
    for study in ("cuomo","muscle","adipose"):
        directory = args.run/study
        if not directory.is_dir():
            continue
        with np.load(args.input_root/(study+".npz")) as source:
            panel = {k:source[k] for k in ("x","rep","ids","genes","groups","culture_ids") if k in source}
        merged = {}
        for fold in sorted(p for p in directory.iterdir() if (p/"results.npz").is_file()):
            try:
                result, metrics = evaluate(fold,panel)
            except ValueError as err:
                if str(err) not in ("Fewer than three training groups for inner leave-one-group-out selection",
                                    "Insufficient replicate measurements in training fold"):
                    raise
                report["folds"][f"{study}/{fold.name}"] = {"unavailable":str(err)}
                continue
            report["folds"][f"{study}/{fold.name}"] = result
            for arm, by in metrics.items():
                dest = merged.setdefault(arm,{})
                if set(dest) & set(by):
                    raise ValueError("Duplicate held-out groups across folds")
                dest.update(by)
        if merged:
            report["studies"][study] = dict(by_group_rmse=merged,
                macro_rmse={k:float(np.mean(list(v.values()))) for k,v in merged.items()}, contrasts=differences(merged))
    if not report["studies"]:
        raise ValueError("No complete evaluated studies found")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Replicate error-in-variables comparisons:", ", ".join(report["studies"]))
