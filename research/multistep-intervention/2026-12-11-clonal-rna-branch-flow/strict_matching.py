"""Paired linear-bridge Flow Matching with the frozen strict WM989 states and shared decoder."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from strict_flow import balanced_route, metrics


BUDGETS = ("0", "A", "AB", "swap_A", "swap_B")


def fingerprint(path):
    h = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def advance(z, g, q, h):
    scale = np.divide(np.expm1(h*g), g, out=np.full_like(g, h), where=g!=0)
    return np.exp(h*g)*z + q*scale


def fit_bridge(x, y, w, rho, bias):
    # Time is uniform on [0,1], independent of the actual, paired clone origin and endpoint.
    v, mid = y-x, (x+y)/2
    mu, mv = w@mid, w@v
    var = w@((mid-mu)**2 + v**2/12)
    cov = w@((mid-mu)*(v-mv))
    lam = max(.1*var.mean(), 1e-7)
    g = np.clip((cov-lam)/(var+lam), -4., 0.)
    q = mv-g*mu
    # Exact consequence of a straight bridge and a diagonal, autonomous field.
    vx, vy = w@((x-w@x)**2), w@((y-w@y)**2)
    np.testing.assert_allclose(cov,(vy-vx)/2,rtol=1e-10,atol=2e-12)
    # Independent three-point Gauss quadrature of raw normal equations and training loss.
    nodes, weights = np.polynomial.legendre.leggauss(3)
    u, weights = (nodes+1)/2, weights/2
    z = x[None]+u[:,None,None]*v
    mass = weights[:,None,None]*w[None,:,None]
    eu = (mass*z).sum((0,1))
    ev = (mass*v).sum((0,1))
    variance = (mass*(z-eu)**2).sum((0,1))
    cross = (mass*(z-eu)*(v-ev)).sum((0,1))
    independent_g = np.clip((cross-lam)/(variance+lam), -4, 0)
    err = max(float(np.max(abs(ag-bg))) for ag,bg in
              ((var,variance),(cov,cross),(g,independent_g),(q,ev-independent_g*eu)))
    np.testing.assert_allclose(np.stack((var,cov,g,q)),np.stack((variance,cross,independent_g,ev-independent_g*eu)),
                               rtol=1e-9,atol=2e-10)
    def loss(rate,drift):
        return (mass*(rate*z+drift-v)**2).sum((0,1)) + lam*(rate+1)**2
    strict_g = np.log(rho)
    strict_q = bias*np.divide(strict_g,np.expm1(strict_g),out=np.ones_like(strict_g),where=strict_g!=0)
    fm_risk, strict_risk = loss(g,q), loss(strict_g,strict_q)
    if np.any(fm_risk > strict_risk + 1e-10*(1+strict_risk)):
        raise ValueError("Fitted field exceeds the feasible endpoint field on its own bridge loss")
    return g,q,dict(bridge_mean=mu,velocity_mean=mv,bridge_variance=var,bridge_velocity_cov=cov,
                    start_variance=vx,end_variance=vy,lam=lam,bridge_objective=fm_risk,
                    endpoint_field_bridge_objective=strict_risk,quadrature_max_error=err)


def evaluate_fold(f, counts, held, fold, input_hash, destination, records):
    tr, en, route = (f[k] for k in ("train_start_rows","train_target_rows","train_route"))
    test = f["test_source"]
    if held in route or np.intersect1d(test,tr).size or not np.isin(tr,f["train_source"]).all():
        raise ValueError("Invalid training support in frozen strict fold")
    suffix = np.array([r.split("to")[1] for r in route])
    panel, mu, D = f["panel_index"][16:], f["readout_mean"], f["branch_decoder"]
    np.testing.assert_allclose(D.T@D,np.eye(7),atol=1e-10)
    states = {b:f["branch_"+b+"_cut"] for b in BUDGETS}
    save = dict(held_route=held,fold=fold,input_fold_sha256=input_hash,train_start_rows=tr,train_target_rows=en,
                train_route=route,test_source=test,target_genes=f["targets"],panel_index=panel,
                readout_mean=mu,decoder=D,test_clone=f["test_clone"],donor_index=f["donor_index"])
    save.update({"branch_"+k+"_cut":v for k,v in states.items()})
    x = (counts[tr][:,panel].toarray()-mu)@D
    y = (counts[en][:,panel].toarray()-mu)@D
    params = {}
    fit_stats = []
    for action in sorted(set(suffix)):
        keep = suffix==action
        w = balanced_route(route[keep])
        g,q,info = fit_bridge(x[keep],y[keep],w,f["branch_"+action+"_rho"],f["branch_"+action+"_shift"])
        params[action] = g,q
        for k,val in dict(info,g=g,q=q).items():
            save[action+"_"+k] = val
        fit_stats.append(dict(held=held,fold=fold,action=action,edges=int(keep.sum()),
                              rates_at_zero=int((g==0).sum()),rates_at_minus4=int((g==-4).sum()),
                              max_quadrature_error=info["quadrature_max_error"]))
    pos = {r:j for j,r in enumerate(test)}
    clones = f["test_clone"]
    estimates = {}
    max_semigroup_error = 0.
    def add(metric,context,label,rows,err):
        for c,e in zip(rows,np.mean(err**2,axis=1)):
            if np.isfinite(e):
                records.append((held,fold,metric,context,label,c,float(e)))
    for key in sorted(k for k in f.files if k.endswith("_test") and "__" not in k):
        r = key[:-5]
        g,q = params[r.split("to")[1]]
        rows = f[key]
        s,e = rows.T
        ix = np.array([pos[i] for i in s],int)
        truth = counts[e][:,panel].toarray()
        change = truth-counts[s][:,panel].toarray()
        np.testing.assert_allclose(truth,f[r+"_truth"],atol=1e-10)
        np.testing.assert_allclose(change,f[r+"_actual_change"],atol=1e-10)
        save[key], save[r+"_truth"], save[r+"_actual_change"] = rows, truth, change
        estimates[r] = ({row:j for j,row in enumerate(s)}, {})
        for b,zall in states.items():
            name = "branch_"+b
            z = zall[ix]
            half = advance(z,g,q,.5)
            end = advance(half,g,q,.5)
            full = advance(z,g,q,1.)
            np.testing.assert_allclose(end,full,rtol=1e-10,atol=1e-10,equal_nan=True)
            finite = np.isfinite(full)
            if finite.any():
                max_semigroup_error = max(max_semigroup_error,float(abs(end-full)[finite].max()))
            pred, delta = mu+end@D.T,(end-z)@D.T
            label = r+"_"+name
            save[label+"_day14"],save[label+"_endstate"] = half,end
            save[label+"_endpoint"],save[label+"_change"] = pred,delta
            estimates[r][1][b] = pred
            if held=="seen" or held==r:
                add("endpoint",r,name,clones[ix],pred-truth)
                add("change",r,name,clones[ix],delta-change)
    for key in sorted(k for k in f.files if k.endswith("_test") and "__" in k):
        pair = key[:-5]
        a,b = pair.split("__")
        if held!="seen" and held not in (a,b):
            raise ValueError("Unexpected unheld pair")
        rows = f[key]
        s,ea,eb = rows.T
        truth = counts[ea][:,panel].toarray()-counts[eb][:,panel].toarray()
        np.testing.assert_allclose(truth,f[pair+"_truth"],atol=1e-10)
        save[key],save[pair+"_truth"] = rows,truth
        ia,pa = estimates[a]
        ib,pb = estimates[b]
        labels = clones[[pos[i] for i in s]]
        for budget in BUDGETS:
            name = "branch_"+budget
            contrast = pa[budget][[ia[i] for i in s]]-pb[budget][[ib[i] for i in s]]
            save[pair+"_"+name+"_contrast"] = contrast
            err = contrast-truth
            add("branch",pair,name,labels,err)
            valid = np.flatnonzero(np.isfinite(err).all(1))
            for j,k in combinations(valid,2):
                mse = float(np.mean((err[j]-err[k])**2))
                for c in labels[[j,k]]:
                    records.append((held,fold,"clone_by_branch",pair,name,c,mse))
    np.savez_compressed(destination,**save)
    return fit_stats,max_semigroup_error


def main(args):
    summary = json.loads((args.strict/"summary.json").read_text())
    count_hash = fingerprint(args.counts)
    if count_hash!=summary["raw_sha256"]["counts"] or args.strict.resolve()==args.out.resolve():
        raise ValueError("Historical counts mismatch or conflicting output location")
    counts = sparse.load_npz(args.counts).tocsr().astype(float)
    denom = np.asarray(counts.sum(1)).ravel()
    counts.data = np.log1p(counts.data*np.repeat(10000/denom,np.diff(counts.indptr)))
    protocols = ["seen",*sorted(summary["each_held_route"])]
    assert len(protocols)==9
    records,diagnostics = [],[]
    semigroup = 0.
    for held in protocols:
        dest = args.out/held
        dest.mkdir(exist_ok=True,parents=True)
        for k in range(5):
            file = args.strict/held/f"fold_{k}.npz"
            with np.load(file,allow_pickle=False) as f:
                stats,err = evaluate_fold(f,counts,held,k,fingerprint(file),dest/file.name,records)
            diagnostics.extend(stats)
            semigroup = max(semigroup,err)
    df = pd.DataFrame(records,columns=["held","fold","metric","route","method","clone","mse"])
    df.to_csv(args.out/"unit_losses.csv",index=False)
    # Verify coverage at the individual clone/route/held/method level against original strict scoring.
    strict_rows = pd.read_csv(args.strict/"unit_losses.csv",usecols=df.columns[:-1])
    strict_rows = strict_rows[strict_rows.method.isin(["branch_"+b for b in BUDGETS])]
    ix = list(df.columns[:-1])
    pd.testing.assert_series_equal(df.groupby(ix).size().sort_index(),strict_rows.groupby(ix).size().sort_index())
    report = dict(folds=5*len(protocols),field_parameters_per_suffix=14,clock_days=28,
                  basis="strict branch decoder, frozen A/B gains and states",
                  assumption="The uniform linear bridge interpolates two clone-library population means. Day 14 and the velocity are model quantities.",
                  fit="Route-balanced paired bridges within each suffix. Each diagonal rate is constrained to [-4,0] per 28 days; regularization .1 times mean bridge variance (floor 1e-7) towards -1, with a free intercept.",
                  attribution="Both fields have seven scalar rates and seven offsets per suffix. The compared historical endpoint fit also uses shrinkage, in endpoint retention coordinates and scaled by initial variance.",
                  limitation="The unregularized slope numerator is half the difference in endpoint variances; clone pairing enters its denominator. Equal marginal variances imply zero unconstrained slope in a nondegenerate coordinate before regularization.",
                  script_sha256=fingerprint(Path(__file__)),strict_summary_sha256=fingerprint(args.strict/"summary.json"),
                  counts_sha256=count_hash,max_two_half_error=semigroup,training_diagnostics=diagnostics,
                  seen=metrics(df[df.held=="seen"]),globally_held_route=metrics(df[df.held!="seen"]),
                  each_held_route={r:metrics(group) for r,group in df[df.held!="seen"].groupby("held")})
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("strict","counts","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    main(ap.parse_args())
