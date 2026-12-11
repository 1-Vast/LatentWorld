"""Hold every predicted marginal fixed and change only the coupling across genes."""
import argparse
import json
from pathlib import Path
import numpy as np

def ranks(x,rng):
    # Shuffle rows jointly first to break exact ties independently by gene.
    noise=rng.random(x.shape)
    return np.lexsort((noise,x),axis=0).argsort(axis=0)

def balanced(x,n,rng):
    picks=[]
    while len(picks)<n:
        picks.extend(rng.permutation(len(x)))
    return x[picks[:n]]

def macro(err, groups):
    by={str(g):float(np.mean(np.asarray(err)[groups==g])) for g in np.unique(groups)}
    return dict(mean=float(np.mean(list(by.values()))), groups=by)

def main(root, dest):
    old=root/'lcw_stage1b_twenty_20261210'
    rc=root/'lcw_stage1b_interval.mYvnpEzU/out'
    data=root/'lcw_stage1b_routes_20261210/large/temporal/edges.npz'
    f0=np.load(data)
    er=np.load(rc/'predictions.npz')
    summary=json.loads((rc/'summary.json').read_text())
    genes=er['genes']; lvl=er['levels']; g=len(genes); n=64
    rng=np.random.default_rng(99434); dirs=rng.normal(size=(g,48)); dirs/=np.linalg.norm(dirs,axis=0)
    train=f0['split']=='train'
    def extract(f,side):
        return [b[m] for b,m in zip(f[side+'_x'][:,:,genes],f[side+'_valid'])]
    tr_y=extract(f0,'target');tr_group=f0['group_id']
    out={};preds={}; maxdev=0.
    for cohort in ('Cuomo','Jerber','HUES8'):
        if cohort=='HUES8':
            f=np.load(old/'external/hues8_edges.npz')
            e=np.load(old/'external/ridge_external_predictions.npz')
            flow=np.load(old/'flow/out/external_open.npz')
            assert np.array_equal(e['genes'],genes)
            assert np.array_equal(e['pairs'],np.c_[flow['i'],flow['j']])
            anchor=e['joint/open']; training_cohort='Cuomo'
        else:
            f=f0
            flow=np.load(old/f'flow/out/winner_{cohort}_open_test.npz')
            selected=er['pairs']
            selected=selected[(f['split'][selected[:,0]]=='test')&(f['background_id'][selected[:,0]]==cohort)]
            assert np.array_equal(selected,np.c_[flow['i'],flow['j']])
            alpha=summary[f'{cohort}/joint/open']['alpha']
            anchor=er[f'{cohort}_joint_open_test_{alpha}'];training_cohort=cohort
        assert np.array_equal(genes,flow['genes'])
        assert (f['source_observed'][:,genes]&f['target_observed'][:,genes]).all() if cohort=='HUES8' else True
        i,j=flow['i'],flow['j'];groups=f['group_id'][i]
        observed,targets=extract(f,'source'),extract(f,'target'); scores={}
        for k,(a,b) in enumerate(zip(i,j)):
            probs=(np.arange(n)+.5)/n
            q=anchor[k].reshape(g,-1)
            sorted_values=np.maximum(0,np.stack([np.interp(probs,lvl,values) for values in q],axis=1))
            tr_ids=np.flatnonzero(train&(f0['background_id']==training_cohort)&(f0['source_time_hours']==f['source_time_hours'][b])&(f0['elapsed_hours']==f['elapsed_hours'][b]))
            assert len(tr_ids)>0
            true=targets[b]; true_proj=np.quantile(true@dirs,lvl,axis=0); true_cov=np.cov(true,rowvar=False); off=~np.eye(g,dtype=bool)
            refgroups=np.unique(tr_group[tr_ids])
            for repeat in range(12):
                local=np.random.default_rng(6739+100*k+repeat)
                ref=local.choice(tr_ids[tr_group[tr_ids]==local.choice(refgroups)])
                patterns={'independent':local.random((n,g)), 'initial':balanced(observed[a],n,local), 'schedule':balanced(tr_y[ref],n,local), 'flow':flow['cloud'][k]}
                for mode,template in patterns.items():
                    x=np.take_along_axis(sorted_values,ranks(template,local),axis=0)
                    maxdev=max(maxdev,float(abs(np.sort(x,axis=0)-sorted_values).max()))
                    err=float(np.mean((np.quantile(x@dirs,lvl,axis=0)-true_proj)**2)**.5)
                    cov=float(np.mean((np.cov(x,rowvar=False)[off]-true_cov[off])**2)**.5)
                    scores.setdefault(mode,[]).append([err,cov])
                    preds.setdefault(f'{cohort}_{mode}',[]).append(x.astype('f4'))
        out[cohort]={m:{metric:macro(np.array(v).reshape(len(i),12,2).mean(1)[:,k],groups) for k,metric in enumerate(('projected_rmse','covariance_rmse'))} for m,v in scores.items()}
        preds[cohort+'_rows']=np.c_[i,j]
    out['max_sorted_marginal_difference']=maxdev
    assert maxdev==0.
    np.savez_compressed(dest/'couplings.npz',**preds,axes=dirs,genes=genes)
    (dest/'summary.json').write_text(json.dumps(out,indent=2))
    print({c:{m:round(v['projected_rmse']['mean'],5) for m,v in out[c].items()} for c in ('Cuomo','Jerber','HUES8')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('dest',type=Path);args=p.parse_args();main(args.root,args.dest)
