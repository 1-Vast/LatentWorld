"""Hold out each first-regimen family x second-drug combination, and two whole lineages."""
from itertools import combinations
from pathlib import Path
import argparse
import re

import numpy as np
from rna import axes, groups


SOURCE = Path('/root/autodl-tmp/lcw_branch_native_functional_20261204a/CHLA9-input.npz')


def ridge(x,y,query):
    xm,ym=x.mean(0),y.mean(0)
    xc=x-xm
    gram=xc @ xc.T / max(1,x.shape[1])
    alpha=max(float(gram.trace()/len(gram)),.05)
    coef=np.linalg.solve(gram+alpha*np.eye(len(gram)),y-ym)
    return ym+((query-xm) @ xc.T/max(1,x.shape[1])) @ coef, (xm,ym,xc,coef)


def run(out,poison=False):
    from collections import defaultdict
    d=np.load(SOURCE)
    x,m,st,ids,acts,rep=[d[k] for k in ('start','mid','stage','ids','actions','rep')]
    y=rep.mean(-1)
    families=np.array([re.sub(r'\d+$','',s) for s in st])
    fam_names=np.unique(families)
    assert len(fam_names)==2
    folds=(np.searchsorted(fam_names,families)[:,None]+groups(acts,4)[None,:])%4
    out.mkdir(exist_ok=True,parents=True)
    outputs=defaultdict(list)
    for pos,held in enumerate(combinations(np.unique(ids),2)):
        train=~np.isin(ids,held)
        pairs=[]
        for s in np.unique(st):
            left=np.flatnonzero((ids==held[0])&(st==s))
            right=np.flatnonzero((ids==held[1])&(st==s))
            if len(left) and len(right) and ((st==s)&train).any():
                assert len(left)==len(right)==1
                pairs.extend([left[0],right[0]])
        te=np.asarray(pairs,dtype=int)
        if not len(te):
            continue
        if poison:
            mid_train=m.copy()
            mid_train[~train]=m[~train]+77
        else:
            mid_train=m
        genes=np.argsort(-((mid_train[train]-x[train]).var(0)+x[train].var(0)),kind='stable')[:128]
        center,proj=axes(np.vstack((x[train][:,genes],mid_train[train][:,genes])),4)
        a=(x[:,genes]-center)@proj
        b=(mid_train[:,genes]-center)@proj
        stages=np.unique(st[train])
        protocol=(st[:,None]==stages[None,:]).astype(float)
        delta=b-a
        mean_d=np.stack([delta[train&(st==s)].mean(0) for s in stages])
        mean_x=np.stack([a[train&(st==s)].mean(0) for s in stages])
        centered_x=a-protocol@mean_x
        pred,res=ridge(centered_x[train],(delta-protocol@mean_d)[train],centered_x)
        avg=protocol@mean_d
        x_scale=np.maximum(x[train].std(0),.2)
        x_raw=(x-x[train].mean(0))/x_scale
        weights=dict(genes=genes,center=center,proj=proj,mean_d=mean_d,mean_x=mean_x,
                     stages=stages,x_scale=x_scale,x_full_center=x[train].mean(0),
                     normalization=np.array('state dot products divided by feature count'),
                     **{f'mid_{k}':v for k,v in zip(('xm','ym','xc','coef'),res)})
        for f in range(4):
            observed=(folds!=f)&train[:,None]
            assert not np.any(observed[te])
            seen_y=y.copy()
            if poison:
                seen_y[~observed]=777.
            # Additive stage and drug fixed effects use only observed train labels.
            j,l=np.where(observed)
            act_oh=np.eye(len(acts))[l]
            design=np.column_stack((np.ones(len(j)),protocol[j],act_oh))
            reg=1e-4*np.eye(design.shape[1])
            par=np.linalg.solve(design.T@design+reg,design.T@seen_y[j,l])
            mu=par[0]+protocol@par[1:1+len(stages),None]+par[None,1+len(stages):]
            residual=seen_y-mu
            weights[f'common_{f}']=par
            for key in ('common','direct','direct_full','open','skip','swap','restart'):
                mat=np.full((len(te),len(acts)),np.nan)
                for drug in range(len(acts)):
                    tr=observed[:,drug]
                    test=(folds[te,drug]==f)
                    if not test.any():
                        continue
                    assert tr.any() and set(families[tr]).isdisjoint(families[te[test]])
                    query=te[test]
                    if key=='common':
                        mat[test,drug]=mu[query,drug]
                        continue
                    if key=='direct_full':
                        src=x_raw[tr]
                        q=x_raw[query]
                    elif key=='direct':
                        src=a[tr]
                        q=a[query]
                    else:
                        src=b[tr]
                        if key=='restart':
                            q=b[query]
                        else:
                            shift=np.zeros_like(pred[te]) if key=='skip' else pred[te]
                            if key=='swap':
                                shift=shift.reshape(-1,2,4)[:,::-1].reshape(-1,4)
                            q=(a[te]+avg[te]+shift)[test]
                    val,model=ridge(src,residual[tr,drug],q)
                    mat[test,drug]=mu[query,drug]+val
                    if key in ('direct','direct_full','open'):
                        # The inference basis is saved once; other restarts share the open head.
                        # Saved indices reconstruct centered fit rows exactly from the
                        # source and stored axes; avoid duplicating whole transcriptomes.
                        for field,value in [('training_rows',np.flatnonzero(tr)),
                                            ('ym',model[1]),('coef',model[3])]:
                            weights[f'{f}_{drug}_{key}_{field}']=value
                outputs[key].append(mat)
            for key,val in [('test',te),('pair',np.full(len(te),pos)),('combo_fold',np.full(len(te),f))]:
                outputs[key].append(val)
        np.savez_compressed(out/f'combo-weights-{pos}.npz',**weights)
    np.savez_compressed(out/'combo.npz',**{k:np.concatenate(v) for k,v in outputs.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--poison',action='store_true')
    args=p.parse_args()
    run(args.out,args.poison)
