"""Fit a common cut with two readout coordinates on training-only factorial RNA."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CODE = np.array([[1,-1,-1,1],[1,-1,1,-1],[1,1,-1,-1],[1,1,1,1]],dtype=float)


def index_cells(units, history, suffix):
    layout = {}
    for u in sorted(set(units)):
        rows = np.where(units == u)[0]
        arm = 2*history[rows]+suffix[rows]
        order = np.argsort(arm)
        if not np.array_equal(arm[order], np.arange(4)):
            raise ValueError(f"Unit {u} does not have one RNA library per cell of the table")
        layout[u] = rows[order]
    return layout


def rollout(g, coefficients, basis):
    hdir, adir, jdir = coefficients@basis
    cut = np.array([[m,*(m*hdir)] for m in (-1.,1.)])
    pred = []
    merged = []
    for m,*position in cut:
        for a in (-1.,1.):
            velocity = a*(adir+m*jdir)
            pred.append(g+(np.asarray(position)+velocity)@basis.T)
            merged.append(g+a*adir@basis.T)
    return cut,np.stack(pred),np.stack(merged)


def fit_fold(expression, unit, history, suffix, held):
    units = np.asarray(unit).astype(str)
    layout = index_cells(units,history,suffix)
    other = sorted(set(units)-{str(held)})
    rows = np.stack([layout[k] for k in other])
    y = np.asarray(expression[rows],dtype=float)
    sel = np.flatnonzero(np.isfinite(y).all(axis=(0,1)) & (y[:,0].mean(0)>np.log(2)))
    if len(sel)<3 or len(other)<2:
        raise ValueError("At least three scored genes and two training units are required")
    effects = (CODE.T@y[:,:,sel])/4
    g,H,A,J = effects.mean(0)
    coef = np.stack([H,A,J])
    # E[inner product on distinct units] estimates squared signal when their noise is independent.
    var_mean = effects[:,1:].var(axis=0,ddof=1).sum(1)/len(other)
    power = np.square(coef).sum(1)
    shrink = np.clip(1-var_mean/np.maximum(power,1e-20),0.,1.)
    shrunk = shrink[:,None]*coef
    full = CODE@np.vstack([g,coef])
    out = dict(held=np.array(held),units=np.array(other),train_rows=rows,test_rows=layout[str(held)],
               score=sel,g=g,H=H,A=A,J=J,train_effects=effects,shrink=shrink,
               full=full,add=full-CODE[:,3,None]*J,shrinkdirect=CODE@np.vstack([g,shrunk]))
    for n in (1,4):
        weights = np.array([[1.],[1.],[np.sqrt(n)]])
        for stem,values in (("",coef),("shrunk",shrunk)):
            D=np.linalg.svd(values*weights,full_matrices=False)[2][:2].T
            cut,pred,merge=rollout(g,values,D)
            if stem=="":
                out.update({f"D{n}":D,f"cut{n}":cut,f"pred{n}":pred,f"merge{n}":merge})
            else:
                out.update({f"Dshrunk{n}":D,f"cutshrunk{n}":cut,f"shrunk{n}":pred})
    return out


def losses(truth,pred):
    residual=pred-truth
    component=CODE.T@residual/4
    parts=(component**2).mean(1)
    branches=residual[1::2]-residual[::2]
    err=dict(zip(("grand_mean","marginal_history","marginal_suffix","interaction"),parts))
    err.update(endpoint=np.mean(residual**2),double_difference=np.mean((branches[1]-branches[0])**2),
               suffix_after_vehicle=np.mean(branches[0]**2),suffix_after_stim=np.mean(branches[1]**2))
    np.testing.assert_allclose(sum(parts),err["endpoint"])
    return err


def main(panel,out):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(panel,allow_pickle=False) as archive:
        expr,unit,h,a,genes=(archive[k] for k in ("expression","unit","history","suffix","gene"))
    unit=unit.astype(str)
    assert len(set(genes))==len(genes) and expr.shape==(len(unit),len(genes))
    names=sorted(set(unit))
    methods=("pred1","pred4","merge1","merge4","full","add","shrunk1","shrunk4","shrinkdirect")
    rows=[]; per={k:{} for k in methods}; diagnostics=[]
    for j,u in enumerate(names):
        fit=fit_fold(expr,unit,h,a,u)
        genes_used=fit["score"]
        truth=np.asarray(expr[np.ix_(fit["test_rows"],genes_used)],dtype=float)
        assert np.isfinite(truth).all()
        np.savez_compressed(out/f"fold_{j}.npz",**fit,truth=truth)
        diagnostics.append(dict(held=u,genes=len(genes_used),training_shrink_H_A_J=fit["shrink"].tolist()))
        for method in methods:
            risk=losses(truth,fit[method])
            per[method][u]={k:float(v) for k,v in risk.items()}
            rows.extend((u,method,k,v) for k,v in risk.items())
    with (out/"scores.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("held","method","metric","mse"));w.writerows(rows)
    aggregate={m:{k:float(np.sqrt(np.mean([v[k] for v in stats.values()]))) for k in next(iter(stats.values()))} for m,stats in per.items()}
    report=dict(panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(),units=names,
                diagnostics=diagnostics,macro_rmse=aggregate,by_unit_mse=per,
                meaning="A common code for two actual suffixes or for pre/post sampling, depending on the study registry. The fourth Hadamard coefficient is one quarter of the actual double difference.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","out"):p.add_argument("--"+k,type=Path,required=True)
    main(**vars(p.parse_args()))

