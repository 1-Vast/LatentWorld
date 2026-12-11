"""Replay cached states and quantify sensitivity to valid monotone marginal CDFs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression

from sum_flow import cdf, load_panel


def project(p):
    # Each row is a CDF at three ordered thresholds for one program.
    return np.concatenate([np.clip(isotonic_regression(v).x,0,1) for v in p.reshape(-1,3)])


def run(panel, root, out):
    _,_,cells = load_panel(panel)
    with np.load(root/"folds.npz",allow_pickle=False) as f:
        rows = {key:f[key] for key in f.files}
    out.mkdir(parents=True,exist_ok=True)
    methods = ("common","direct_ridge","direct_rbf","flow_static_endpoint","flow_static","flow_future")
    names = rows["method"].tolist()
    results = {}
    records = []
    max_replay = 0.
    for i,(phase,d,pair) in enumerate(zip(rows["phase"],rows["donor_index"],rows["pair_index"])):
        full = [h for h in range(6) if phase=="seen" or h not in pair]
        prefix = str(d)+"_"+"_".join(map(str,full))+"_"
        x = np.stack([np.mean([cdf(cells[t,h,0][1],rows["cuts"][i]) for t in rows["train_donor"][i]],0) for h in pair])
        for m in methods:
            delta = rows["pred"][i,names.index(m)]
            with np.load(root/"weights"/(prefix+m+".npz"),allow_pickle=False) as w:
                z = (x-w["center"])@w["basis"]
                y0 = w["ref_bias"]+z@w["ref_w"]
                if m=="flow_future":
                    np.testing.assert_allclose(z,rows["states"][i],atol=1e-12)
                    cached = rows["states"][i]
                    def continue_plan(a,steps):
                        u, v = 0.,np.zeros_like(cached)
                        for dt in steps:
                            u += a*dt
                            v += a*dt*cached
                        return w["ref_bias"]+cached@w["ref_w"]+u*w["delta_bias"]+v@w["delta_w"]
                    err = (continue_plan(1,[.25,.75])-continue_plan(0,[1]))-delta
                    max_replay=max(max_replay,float(np.max(np.abs(err))))
            for label,ref in (("model",y0),("same_reference",x)):
                raw=np.stack([ref,ref+delta],axis=1)
                projected=np.stack([[project(r) for r in hist] for hist in raw])
                reshaped=raw.reshape(2,2,5,3)
                invalid=((reshaped.min(-1)<-1e-10)|(reshaped.max(-1)>1+1e-10)|
                         (np.diff(reshaped,axis=-1).min(-1)<-1e-10))
                e=projected[:,1]-projected[:,0]-rows["truth"][i]
                raw_err=delta-rows["truth"][i]
                vals=[np.mean((e[0]-e[1])**2),np.mean(e**2),np.mean(invalid),
                      np.mean((raw_err[0]-raw_err[1])**2),np.max(np.abs(raw-projected))]
                records.append((i,m,label,raw,projected))
                results.setdefault(str(phase),{}).setdefault(m,{}).setdefault(label,[]).append(vals)
    assert max_replay < 1e-12
    for phase in results.values():
        for method in phase.values():
            for label,v in method.items():
                arr=np.array(v)
                d,b,invalid,raw,_=arr.mean(0)
                method[label]=dict(projected_double_rmse=np.sqrt(d),projected_branch_rmse=np.sqrt(b),
                                   fraction_invalid_program_curves=invalid,raw_double_rmse=np.sqrt(raw),
                                   max_abs_probability_correction=arr[:,4].max())
    fold,method,background,raw,valid=map(np.stack,zip(*records))
    np.savez_compressed(out/"replay.npz",fold=fold,method=method,background=background,raw=raw,valid=valid)
    (out/"summary.json").write_text(json.dumps(dict(max_abs_cached_suffix_replay_error=max_replay,
          scores=results),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","run","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    run(args.panel,args.run,args.out)
