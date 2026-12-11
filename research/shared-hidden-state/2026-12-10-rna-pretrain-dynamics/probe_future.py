"""Test whether origin RNA adds held-culture future information to an open-loop midpoint."""
import argparse
import json
from pathlib import Path

import numpy as np


def kernel(x, w, train, stage):
    centered = x.copy()
    for k in np.unique(stage):
        ids = train & (stage == k)
        centered[stage == k] -= np.average(x[ids], axis=0, weights=w[ids])
    scale = np.sqrt(np.average(centered[train]**2, axis=0, weights=w[train]))
    scale[scale < 1e-7] = 1.
    centered /= scale
    K = centered @ centered[train].T
    energy = np.average(K[train].diagonal(), weights=w[train])
    return K / max(energy, 1e-12)


def metric(y, pred, pool, mask):
    rmse = np.mean((y[mask]-pred[mask])**2, axis=1)**.5
    per_pool = {str(g):float(rmse[pool[mask]==g].mean()) for g in np.unique(pool[mask])}
    return dict(mean=float(np.mean(list(per_pool.values()))), by_pool=per_pool)


def fit_kernel(K, residual, ref, w, train, val, pool):
    sw = np.sqrt(w[train]/w[train].sum())
    train_K = K[train] * sw[:,None] * sw[None,:]
    eig, basis = np.linalg.eigh(train_K)
    projected = basis.T @ (sw[:,None]*residual[train])
    similarity = (K*sw[None,:]) @ basis
    best = None
    for penalty in (.001,.01,.1,1.,10.):
        out = ref + similarity @ (projected/(np.maximum(eig,0)[:,None]+penalty))
        score = metric(residual+ref,out,pool,val)['mean']
        if best is None or score < best[0]:
            best = score,penalty,out
    return best


def main(args):
    with np.load(args.pred,allow_pickle=False) as data, np.load(args.edges,allow_pickle=False) as edge:
        first,last = data['first'],data['last']
        src, end, group = data['source_rna'],data['end_rna'],data['group_id']
        stages = edge['source_time_hours'][first]
        np.testing.assert_array_equal(group,edge['group_id'][first])
        np.testing.assert_array_equal(edge['target_id'][first],edge['source_id'][last])
        report, all_pred = {}, {'first':first,'last':last}
        for study in np.unique(data['background_id']):
            ii = np.flatnonzero(data['background_id']==study)
            stage,pool,role = stages[ii],group[ii],data['split'][ii]
            train,val,test = [role==r for r in ('train','val','test')]
            axes = np.flatnonzero(np.isfinite(end[ii[train]]).all(0) & np.isfinite(src[ii[train]]).all(0))
            y = end[np.ix_(ii,axes)]
            x = src[np.ix_(ii,axes)]
            if not np.isfinite(y).all() or not np.isfinite(x).all():
                raise ValueError('Unmeasured gene on training-defined axis')
            w = np.zeros(len(ii))
            for g in np.unique(pool[train]):
                in_pool = train & (pool==g)
                w[in_pool] = 1/in_pool.sum()
            ref = np.empty_like(y)
            for k in np.unique(stage):
                mask = train & (stage==k)
                ref[stage==k] = np.average(y[mask],axis=0,weights=w[mask])
            residual = y-ref
            origin = kernel(x,w,train,stage)
            result = {'reference':metric(y,ref,pool,test)}
            for arm in ('frozen','detach','joint'):
                mid = kernel(data[arm+'_mid_z'][ii].astype(float),w,train,stage)
                candidates = []
                for weight in (0.,.25,.5,.75,1.):
                    score,penalty,out = fit_kernel((1-weight)*mid+weight*origin,
                                                  residual,ref,w,train,val,pool)
                    candidates.append((score,penalty,weight,out))
                for label,fit in [('mid',candidates[0]),('origin',candidates[-1]),
                                  ('mid_and_origin',min(candidates,key=lambda c:c[0]))]:
                    score,alpha,weight,out = fit
                    tag = arm+'_'+label
                    result[tag] = {**metric(y,out,pool,test),'val':score,'origin_weight':weight,'ridge':alpha}
                    all_pred[str(study)+'_'+tag] = out
            report[str(study)] = result
            all_pred[str(study)+'_axes'],all_pred[str(study)+'_rows'] = axes,ii
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/'probe_predictions.npz',**all_pred)
    (args.out/'probe_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('pred','edges','out'):
        p.add_argument('--'+key, type=Path, required=True)
    main(p.parse_args())
