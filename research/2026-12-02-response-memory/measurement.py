"""Measure clone sampling repeatability and test available origin dispersion."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def unit_rmse(pred, truth):
    return np.sqrt(np.mean((pred-truth)**2, axis=-1))


def train_map(x, y, query, penalty):
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1
    x, query = (x-center)/scale, (query-center)/scale
    kernel = x @ x.T / x.shape[1]
    coef = np.linalg.solve(kernel + penalty*np.eye(len(x)), y-y.mean(0))
    return y.mean(0) + (query @ x.T / x.shape[1]) @ coef


def fit(x, m, y, has_m, has_y, train, query, penalty):
    m_pred = train_map(x[train & has_m], m[train & has_m], x[query], penalty)
    both = train & has_m & has_y
    return train_map(m[both], y[both], m_pred, penalty)


def compare(x, y):
    differences = np.asarray(x)-y
    rng = np.random.default_rng(817)
    boot = rng.choice(differences, (5000, len(differences)), replace=True).mean(1)
    return dict(mean=float(differences.mean()), ci95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int(np.sum(differences < -1e-10)), n=len(differences))


def repeatability(values, row, stage, counts, ids):
    # Half A and half B are disjoint samples from each measured terminal arm.
    eligible = np.flatnonzero((counts[:,0]>0) & (counts[:,3:5].min(1)>=2))
    rng = np.random.default_rng(9771)
    matrix = np.zeros((len(eligible),len(eligible)))
    for _ in range(100):
        left, right = [], []
        for i in eligible:
            arm1, arm2 = [], []
            for s in (3,4):
                ix = rng.permutation(np.flatnonzero((row==i)&(stage==s)))
                a,b = np.array_split(ix,2)
                arm1.append(values[a].mean(0))
                arm2.append(values[b].mean(0))
            left.append(arm1[0]-arm1[1])
            right.append(arm2[0]-arm2[1])
        distance = unit_rmse(np.array(left)[:,None], np.array(right)[None,:])
        matrix += (distance+distance.T)/200.
    identity = np.diag(matrix).mean()
    others = matrix[~np.eye(len(matrix),dtype=bool)].mean()
    perm = np.array([matrix[np.arange(len(matrix)),rng.permutation(len(matrix))].mean() for _ in range(4999)])
    report = dict(n=len(matrix), split_draws=100, own=float(identity), wrong=float(others),
                  own_minus_wrong=float(identity-others), permutations=4999,
                  p_one_sided=float((1+np.sum(perm <= identity))/(1+len(perm))),
                  clone=ids[eligible].tolist())
    return report, matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.cells) as f:
        values,row,stage,counts,ids = [f[k] for k in ("x","row","stage","counts","clone")]
        recovery = float(f["mean_error"])
    mean = np.zeros((len(ids),5,values.shape[1]))
    np.add.at(mean,(row,stage),values)
    mean /= np.maximum(counts[:,:,None],1)
    n = counts[:,0]
    sd = np.zeros_like(mean[:,0])
    for i in np.flatnonzero(n>=2):
        sd[i] = values[(row==i)&(stage==0)].std(0,ddof=1)*np.sqrt((n[i]-1)/n[i])
    x = mean[:,0]
    count_features = np.column_stack([np.log1p(n), n>=2])
    features = dict(mean=x, count=np.column_stack([x,count_features]),
                    set_sd=np.column_stack([x,count_features,sd]),
                    deterministic=np.column_stack([x,count_features,np.tanh(x)*(n>=2)[:,None]]))
    mid, end = mean[:,1]-mean[:,2], mean[:,3]-mean[:,4]
    has_m, has_y = counts[:,1:3].min(1)>0, counts[:,3:5].min(1)>0
    strata = 2*has_m.astype(int)+has_y
    fold = np.zeros(len(ids),int)
    for stratum in np.unique(strata):
        ix = sorted(np.flatnonzero(strata==stratum),key=lambda i:sha256(f"v4-outer/{ids[i]}".encode()).digest())
        fold[ix] = np.arange(len(ix))%5
    choices,folds = {}, []
    methods = list(features)+["common","direct","real_mid"]
    preds = {k:np.full_like(end,np.nan) for k in methods}
    for f in range(5):
        dev = fold==(f+1)%5
        train = (fold!=f)&~dev
        test = (fold==f)&has_y
        fit_pool = fold!=f
        choices[str(f)]={}
        for key,feat in features.items():
            scores = []
            for penalty in (.1,1.,10.):
                val = fit(feat,mid,end,has_m,has_y,train,dev&has_y,penalty)
                scores.append(unit_rmse(val,end[dev&has_y]).mean())
            best = (.1,1.,10.)[int(np.argmin(scores))]
            choices[str(f)][key]=dict(penalty=best, dev=list(scores))
            preds[key][test]=fit(feat,mid,end,has_m,has_y,fit_pool,test,best)
        preds["common"][test] = end[fit_pool&has_y].mean(0)
        direct_val = [unit_rmse(train_map(x[train&has_y],end[train&has_y],x[dev&has_y],a),end[dev&has_y]).mean() for a in (.1,1.,10.)]
        a = (.1,1.,10.)[int(np.argmin(direct_val))]
        preds["direct"][test] = train_map(x[fit_pool&has_y],end[fit_pool&has_y],x[test],a)
        both = fit_pool&has_y&has_m
        preds["real_mid"][test&has_m] = train_map(mid[both],end[both],mid[test&has_m],choices[str(f)]["set_sd"]["penalty"])
        folds.append(dict(fold=f,train=ids[train].tolist(),dev=ids[dev].tolist(),test=ids[test].tolist()))
    samples = {"all":has_y,"more_than_one_origin_cell":has_y&(n>=2),"observed_d4":has_y&has_m}
    report = {}
    for name, take in samples.items():
        er = {k:unit_rmse(v[take],end[take]) for k,v in preds.items() if np.isfinite(v[take]).all()}
        report[name] = dict(n=int(take.sum()),rmse={k:float(v.mean()) for k,v in er.items()},
                            set_minus={k:compare(er["set_sd"],er[k]) for k in ("count","mean","deterministic","common","direct")})
    reliability,matrix = repeatability(values,row,stage,counts,ids)
    np.savez_compressed(args.out/"predictions.npz",clone=ids,cell_counts=counts,fold=fold,truth=end,
                        half_distance=matrix,**preds)
    out=dict(coverage=dict(clones=len(ids),end=int(has_y.sum()),single_d2=int((has_y&(n==1)).sum()),
                           both_d4_d6=int((has_m&has_y).sum()),raw_mean_max_error=recovery),
             performance=report, repeatability=reliability, choices=choices, folds=folds)
    (args.out/"measurement.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({"coverage":out["coverage"],"repeatability":reliability,"all":report["all"]["rmse"]}))


if __name__=="__main__":
    main()
