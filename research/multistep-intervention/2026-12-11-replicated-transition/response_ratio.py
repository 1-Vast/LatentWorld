"""Post-hoc test of biological response calibration, using only target naive controls for transport."""
import argparse
import json
from pathlib import Path

import numpy as np

from priming_transfer import arm_rows, predicted, source_model


def run(source, target, out, verify_only):
    with np.load(target,allow_pickle=False) as f:
        names,rows=arm_rows(f["history"],f["action"],f["unit"].astype(str))
        genes,cols,source_preds,a,m,panels=source_model(source,f["gene"].astype(str))
        y=f["expression"][:,cols]
    g=m["source_groups"]
    vs=g.var(1,ddof=1)/g.shape[1]
    va=vs[0]+vs[1]
    # Remove the sampling covariance induced by reusing a source arm in both contrasts.
    num_b1=a*m["b1"]+vs[1]
    num_b0=a*m["b0"]-vs[0]
    num_j=a*m["j"]+va
    np.testing.assert_allclose(num_b1,num_b0+num_j,atol=2e-13)
    # Positive denominator and ridge floor estimated on source only, in squared log2 units.
    penalty=float(np.median(a*a+va))
    den=a*a+va+penalty
    base=num_b0/den
    slope=num_b1/den
    interaction=num_j/den
    # Aggregate slope uses only source readouts and is shared by all genes.
    pooled=num_b1.sum()/den.sum()
    # Negative control shuffles source ratios among genes in the same signed naive-response decile.
    rng=np.random.default_rng(3481)
    shuffled=slope.copy()
    for block in np.array_split(np.argsort(a,kind="stable"),10):
        shuffled[block]=rng.permutation(slope[block])
    losses={};markers={};naive_risk={}
    out.mkdir(parents=True,exist_ok=True)
    for i,u in enumerate(names):
        train=np.arange(len(names))!=i
        legal=y[rows[train,:2]]
        av=(legal[:,1]-legal[:,0]).mean(0)
        original,scale=predicted(source_preds,a,legal)
        preds=dict(zero=np.zeros_like(a), original_scale=original["cal_full"],
                   naive_shared_slope=pooled*av, matched_direct=slope*av,
                   ordinary_expanded=(base+interaction)*av, only_base=base*av,
                   sign_gated=(base+m["stable"]*interaction)*av,
                   soft_gated=(base+m["weight"]*interaction)*av,
                   shuffled=shuffled*av)
        np.testing.assert_allclose(preds["matched_direct"],preds["ordinary_expanded"],atol=1e-12)
        truth=y[rows[i,2]]-y[rows[i,1]]
        actual_naive=y[rows[i,1]]-y[rows[i,0]]
        for key,sel in panels.items():
            if not len(sel):continue
            for method,v in preds.items():
                losses.setdefault(key,{}).setdefault(method,{})[str(u)]=float(np.mean((v[sel]-truth[sel])**2))
            naive_risk.setdefault(key,{})[str(u)]=dict(zero=float(np.mean(actual_naive[sel]**2)),
                source_scaled=float(np.mean((scale*a[sel]-actual_naive[sel])**2)),other_vials=float(np.mean((av[sel]-actual_naive[sel])**2)))
            if key in ("FKBP5","ZBTB16"):
                k=sel.item()
                markers.setdefault(key,{})[str(u)]=dict(actual=float(truth[k]),source_naive=float(a[k]),
                  source_history=float(m["b1"][k]),target_naive_other_vials=float(av[k]),
                  coefficient=float(slope[k]),predicted=float(preds["matched_direct"][k]))
        arrays=dict(genes=genes,rows=rows,calibration_rows=rows[train,:2],slope=slope,base=base,
                    interaction=interaction,scale=scale,per_gene_naive=av,truth=truth,**preds)
        path=out/f"vial_{u}.npz"
        if verify_only:
            with np.load(path,allow_pickle=False) as f:
                assert set(f.files)==set(arrays)
                for k,v in arrays.items():np.testing.assert_array_equal(f[k],v)
        else:
            np.savez_compressed(path,**arrays)
    rmse={k:{m:float(np.sqrt(np.mean(list(z.values())))) for m,z in v.items()} for k,v in losses.items()}
    summary=dict(source_ridge_square=penalty,source_global_slope=float(pooled),rmse=rmse,by_unit=losses,
                 naive_task=naive_risk,markers=markers,excluded_target_arms="All five Dex-to-Dex target samples excluded from fitting, one from each vial.",
                 scope="Post-hoc sensitivity transfer in independent cultures; direct and uncontracted state expansions are algebraically identical.")
    if verify_only:
        assert json.loads((out/"summary.json").read_text())==summary
    else:
        (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","target","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--verify-only",action="store_true")
    run(**vars(p.parse_args()))
