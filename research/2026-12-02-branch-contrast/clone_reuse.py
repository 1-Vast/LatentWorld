"""Audit mean and clone-specific D6 RNA contrasts on the historical LARRY split."""
import argparse
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def rms(x):
    return np.sqrt(np.mean(x**2, axis=-1))


def summary(p, y):
    p_avg, y_avg = p.mean(0), y.mean(0)
    pc, yc = p-p_avg, y-y_avg
    mean_mse = float(np.mean((p_avg-y_avg)**2))
    diff_mse = float(np.mean((pc-yc)**2))
    energy = float(np.mean(yc**2))
    np.testing.assert_allclose(mean_mse+diff_mse, np.mean((p-y)**2), atol=1e-12)
    def cosine(a, b):
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.sum(a*b)/denom) if denom > 1e-12 else None
    return dict(rmse=float(rms(p-y).mean()), pooled_rmse=float(np.sqrt(mean_mse+diff_mse)),
                mean_direction_cosine=cosine(p_avg,y_avg), mean_target_rms=float(rms(y_avg)),
                mean_prediction_rms=float(rms(p_avg)), mean_error_rms=float(np.sqrt(mean_mse)),
                clone_residual_rmse=float(np.sqrt(diff_mse)), clone_truth_residual_rms=float(np.sqrt(energy)),
                clone_prediction_residual_rms=float(np.sqrt(np.mean(pc**2))),
                clone_residual_skill=float(1-diff_mse/energy), clone_residual_cosine=cosine(pc,yc))


def matched_comparison(delta):
    n = len(delta)
    indices = np.random.default_rng(1723).integers(0,n,(4000,n))
    boot = delta[indices].mean(1)
    return dict(rmse_difference=float(delta.mean()), improved=int(np.sum(delta < -1e-12)),
                tied=int(np.sum(abs(delta) <= 1e-12)), clones=n,
                clone_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())


def swaps(source, mids, tails, truth, anchored):
    # Every off-diagonal is a different wrong clone; rows keep their own D6 reference.
    n = len(source)
    hij = source[:,None,:]-source[None,:,:] if anchored else np.zeros((n,1,source.shape[-1]))
    p = tails[0](mids[0][None,:,:]+hij) - tails[1](mids[1][None,:,:]+hij)
    costs = rms(p - truth[:,None,:])
    own = costs.diagonal()
    wrong = (costs.sum(1)-own)/(n-1)
    indices = np.arange(n)
    assignment = np.array([costs[indices,perm].mean() for perm in permutations(range(n))])
    # For a wrong whole-midpoint permutation the set of predictions is preserved.
    # Score each wrong source individually, keeping the true cohort mean fixed.
    target_center = truth.mean(0)
    own_center = p[indices,indices].mean(0)
    centered_costs = rms((p-own_center) - (truth[:,None]-target_center))
    own_c = centered_costs.diagonal()
    wrong_c = (centered_costs.sum(1)-own_c)/(n-1)
    return dict(own_rmse=float(own.mean()), wrong_rmse=float(wrong.mean()),
                own_minus_wrong=matched_comparison(own-wrong),
                centered_own_rmse=float(own_c.mean()), centered_wrong_rmse=float(wrong_c.mean()),
                centered_own_minus_wrong=matched_comparison(own_c-wrong_c),
                permutations=len(assignment), identity_fraction_as_good_or_better=float(np.mean(assignment<=own.mean()+1e-12)),
                permutation_mean=float(assignment.mean())), costs, centered_costs


def replay(weights):
    def apply(key):
        matrix, offset = weights["clone_"+key+"_weight"], weights["clone_"+key+"_bias"]
        return lambda a: a@matrix+offset
    return {key: apply(key) for key in ("01","02","13","24","contrast")}


def fit_maps(x, count, train, lambdas, ridge_fit):
    def edge(a,b):
        ok=train&(count[:,a]>0)&(count[:,b]>0)
        return ridge_fit(x[ok,a], x[ok,b], lambdas["open"])
    paired = train & (count[:,[0,3,4]] > 0).all(1)
    maps = {str(a)+str(b): edge(a,b) for a,b in ((0,1),(0,2),(1,3),(2,4))}
    maps["contrast"] = ridge_fit(x[paired,0], x[paired,3]-x[paired,4], lambdas["direct_paired_contrast"])
    return maps


def raw_paths(x, mask, maps, mode):
    if mode=="direct":
        return maps["contrast"](x[mask,0])
    mid = [f(x[mask,0]) for f in (maps["01"],maps["02"])] if mode=="open" else [x[mask,k] for k in (1,2)]
    return maps["13"](mid[0])-maps["24"](mid[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path("/root/autodl-tmp/lcw_three_tests_20261202a"))
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    root=Path("/root/autodl-tmp")
    if not root.is_dir() or not all(p.resolve().is_relative_to(root) for p in (args.archive,args.out)):
        raise RuntimeError("Run with the authorized server archive and output path")
    args.out.mkdir(exist_ok=True,parents=True)
    a=args.archive
    sys.path.insert(0,str(a))
    from codec import fit as ridge_fit
    with np.load(a/"larry.npz",allow_pickle=False) as d:
        x,count,split,ids,arms = [d[k] for k in ("x","count","split","clone","arms")]
    y=x[:,3]-x[:,4]
    paired=(count[:,[0,3,4]]>0).all(1)
    complete=(count>0).all(1)
    train=split=="train"
    assert len(set(ids))==len(ids) and list(arms)==["G-csf","M-csf"]
    modes=("direct","open","restart")
    eligible={"direct":paired,"open":paired,"restart":complete}
    lambdas=json.loads((a/"clones.json").read_bytes())["chosen"]
    with np.load(a/"selected-readouts.npz",allow_pickle=False) as w:
        maps=replay(w)
    # Three disjoint within-training folds, stratified on coverage only.
    folds=np.full(len(ids),-1)
    for mask in (complete,paired&~complete,~paired):
        keys=sorted(np.flatnonzero(train&mask), key=lambda i:hashlib.sha256(f"clone-cal-v1/{ids[i]}".encode()).digest())
        folds[keys]=np.arange(len(keys))%3
    blocks={m:[] for m in modes}
    for h in range(3):
        fit=train&(folds!=h)
        sub=fit_maps(x,count,fit,lambdas,ridge_fit)
        center=y[fit&paired].mean(0)
        for mode in modes:
            tr,ev=fit&eligible[mode],(folds==h)&eligible[mode]
            centered=raw_paths(x,ev,sub,mode) - raw_paths(x,tr,sub,mode).mean(0)
            blocks[mode].append((centered,y[ev]-center))
    gains={}
    for mode in modes:
        feature,target=(np.concatenate(v) for v in zip(*blocks[mode],strict=True))
        gains[mode]=float(np.clip(np.sum(feature*target)/max(np.sum(feature**2),1e-15),0,1))
    mu=y[train&paired].mean(0)
    ref={m:raw_paths(x,train&eligible[m],maps,m).mean(0) for m in modes}
    historic=x[train&(count[:,3]>0),3].mean(0)-x[train&(count[:,4]>0),4].mean(0)
    calibration_path=args.out/"clone-calibration.npz"
    np.savez_compressed(calibration_path, paired_mean=mu, **{"center_"+m:ref[m] for m in modes},
                        **{"gain_"+m:gains[m] for m in modes})
    names=("larry.npz","codec.py","selected-readouts.npz","clones.json","clones-pred.npz")
    freeze=dict(sha256={name:sha(a/name) for name in names}, code_sha256=sha(Path(__file__)),
                calibration_sha256=sha(calibration_path), penalties=lambdas,gains=gains,
                counts={r:dict(paired=int(((split==r)&paired).sum()),complete=int(((split==r)&complete).sum()))
                        for r in ("train","dev","test")})
    dump(args.out/"clone-freeze.json",freeze)
    arrays={}
    result={"freeze_sha256":sha(args.out/"clone-freeze.json")}
    with np.load(a/"clones-pred.npz",allow_pickle=False) as expected:
        for tag,mask in (("paired",paired),("complete",complete)):
            use=(split=="test")&mask
            source,truth=x[use,0],y[use]
            np.testing.assert_array_equal(ids[use],expected[tag+"_clone"])
            archive_y=expected[tag+"_truth"]
            np.testing.assert_allclose(truth,archive_y[:,0]-archive_y[:,1],atol=1e-10,rtol=0)
            raw_names={"direct":"direct_paired_contrast","open":"open","restart":"restart"}
            available=modes if tag=="complete" else modes[:2]
            pred={"zero":np.zeros_like(truth),"historical_mean":np.broadcast_to(historic,truth.shape),
                  "paired_train_mean":np.broadcast_to(mu,truth.shape)}
            for m in available:
                pred[m]=raw_paths(x,use,maps,m)
                prev=expected[tag+"_p_"+raw_names[m]]
                np.testing.assert_allclose(pred[m],prev[:,0]-prev[:,1],atol=1e-10,rtol=0)
                pred["cal_"+m]=mu+gains[m]*(pred[m]-ref[m])
            frozen_mean=expected[tag+"_p_mean"]
            np.testing.assert_allclose(pred["historical_mean"],frozen_mean[:,0]-frozen_mean[:,1],atol=1e-10,rtol=0)
            fits={k:summary(v,truth) for k,v in pred.items()}
            comparisons=[("open","direct"),("cal_open","cal_direct"),("cal_open","paired_train_mean"),
                         ("cal_direct","paired_train_mean"),("open","historical_mean")]
            if tag=="complete":
                comparisons += [("restart","open"),("cal_restart","cal_open"),("cal_restart","paired_train_mean")]
            for m in available:
                comparisons.append(("cal_"+m,m))
            paired_differences={u+"_minus_"+v: matched_comparison(rms(pred[u]-truth)-rms(pred[v]-truth)) for u,v in comparisons}
            tails=(maps["13"],maps["24"])
            p_mid=(maps["01"](source),maps["02"](source))
            swap_cases={"predicted_whole":(p_mid,False),"predicted_change":(p_mid,True)}
            if tag=="complete":
                actual=(x[use,1],x[use,2])
                swap_cases.update(measured_whole=(actual,False),measured_change=(actual,True))
            exchanges={}
            for case,(mid,anchored) in swap_cases.items():
                ex,cost,centered_cost=swaps(source,mid,tails,truth,anchored)
                np.testing.assert_allclose(ex["own_rmse"],fits["restart" if case.startswith("measured") else "open"]["rmse"],atol=1e-10,rtol=0)
                exchanges[case]=ex
                arrays[tag+"_swap_"+case]=cost
                arrays[tag+"_centered_swap_"+case]=centered_cost
            result[tag]=dict(clones=len(truth),scores=fits,comparisons=paired_differences,swaps=exchanges)
            arrays[tag+"_clone"]=ids[use]
            arrays[tag+"_truth"]=truth
            arrays.update({tag+"_p_"+k:v for k,v in pred.items()})
    np.savez_compressed(args.out/"clone-reuse-predictions.npz",**arrays)
    result["predictions_sha256"]=sha(args.out/"clone-reuse-predictions.npz")
    dump(args.out/"clone-reuse.json",result)
    print(json.dumps({"gains":gains,"counts":freeze["counts"],"out":str(args.out)}))


if __name__=="__main__":
    main()
