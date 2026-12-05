"""Isolate the signed contribution to squared branch error and check blind prediction."""
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from adapter import Fold,KernelFit,valid
from run import SPECS,clone,coefficients,deploy,stratify,write


def moment(target,skip,delta):
    resid=target-skip
    cross=float(np.mean(resid*delta))
    power=float(np.mean(delta**2))
    old=float(np.mean(resid**2))
    new=float(np.mean((resid-delta)**2))
    np.testing.assert_allclose(new-old,power-2*cross,atol=1e-12)
    return np.array([cross,power,old,new])


def aggregate(rows):
    values=np.stack([np.mean(g,axis=0) for g in rows.values()])
    cross,power,old,new=values.mean(0)
    scale=cross/power
    return dict(n=len(values),residual_dot_update=float(cross),update_energy=float(power),
                skip_mse=float(old),open_mse=float(new),mse_increase=float(new-old),
                retrospective_best_nonnegative_scale=float(np.clip(scale,0,1)),
                direction_cos=float(cross/np.sqrt(old*power)))


def main():
    ids,x,m,y,rep,pat,outer=clone()
    log=json.loads(Path('lock.json').read_text())
    held_ridge=[]; blinded=[]; ranks=[]; values=defaultdict(list)
    for f in range(3):
        tr=np.flatnonzero(outer!=f); q=np.flatnonzero((outer==f)&valid(x)&valid(y))
        p=np.load(f'predictions/test{f}.npz')
        for i,g in enumerate(q):
            values[int(ids[g])].append(moment(y[g],p['skip'][i],p['effect'][i]))
        tune=stratify(ids[tr],pat[tr],f'midstate150-inner-{f}',4)
        # An additional compulsory direct ridge avoids conflating a development fallback with a fitted straight-line comparator.
        t=tr[(tune!=0)&valid(x[tr])&valid(y[tr])]
        v=tr[(tune==0)&valid(x[tr])&valid(y[tr])]
        regs=np.geomspace(.01,100,15)
        err=lambda a,b:np.sqrt(np.mean((a-b)**2,axis=-1))
        losses=[err(y[v],KernelFit(x[t],y[t],r)(x[v])).mean() for r in regs]
        best=regs[np.argmin(losses)]
        t=tr[valid(x[tr])&valid(y[tr])]
        pred=KernelFit(x[t],y[t],best)(x[q])
        held_ridge.append(err(y[q],pred))
        # Replace every finite outer held midpoint, repeated midpoint, and endpoint before rebuilding the estimator.
        other=[a.copy() for a in (m,y,rep)]
        for a in other:
            mask=np.isfinite(a)
            mask[tr]=False
            a[mask]=7.3
        fold=Fold(x,*other,tr)
        w=[coefficients(log[f]['rounds'],tag) for tag in ('open','direct')]
        reloaded=deploy(fold,q,*w)
        for tag in ('open','direct','skip','common','mid'):
            blinded.append(float(np.max(abs(p[tag]-reloaded[tag]))))
        groups=tr[valid(rep[tr,0])&valid(rep[tr,1])]
        # RNA-sampling noise can be estimated only among eligible sibling groups.
        r0,r1=rep[groups,0],rep[groups,1]
        r0=r0-r0.mean(0);r1=r1-r1.mean(0)
        rho=(r0*r1).sum(0)/np.maximum(np.sqrt((r0**2).sum(0)*(r1**2).sum(0)),1e-10)
        ranks.append(dict(fold=f,sibling_pairs=len(groups),positive_reliability=int((rho>0).sum()),
                          median_reliability=float(np.median(rho)),direct_ridge_penalty=float(best)))
    clone_result=aggregate(values)
    values=defaultdict(list); rows=json.loads(Path('menus.json').read_text()); menus=defaultdict(list)
    for menu,line,a,u in rows:menus[line,menu].append((a,u))
    for f,held in enumerate(itertools.combinations(range(6),2)):
        p=np.load(f'predictions/lung{f}.npz')
        for i,g in enumerate(held):
            local=[]
            for (line,menu),obs in menus.items():
                if line!=g or len(obs)<2:continue
                a,v=zip(*obs); a=np.array(a);v=np.array(v)
                ia,ib=np.triu_indices(len(v),1)
                local.append(moment(v[ia]-v[ib],p['skip'][i,a[ia]]-p['skip'][i,a[ib]],
                                    p['effect'][i,a[ia]]-p['effect'][i,a[ib]]))
            values[g].append(np.mean(local,axis=0))
    assert max(blinded)<1e-12
    write('audit.json',dict(clone=clone_result,lung=aggregate(values),repeat_support=ranks,
                            fitted_full_ridge=float(np.concatenate(held_ridge).mean()),
                            test_label_replacement_checks=len(blinded),max_effect_of_replacement=max(blinded)))
    print(Path('audit.json').read_text(),flush=True)


if __name__=='__main__':main()
