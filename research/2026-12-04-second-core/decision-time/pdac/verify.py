import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from run import Task, GRID, kernel, item, evaluate


class Competitor(Task):
    @lru_cache(None)
    def simple(self,train,h,c):
        ids=list(train); y=self.y[ids]; x=self.features(c)
        base=np.nanmean(y,axis=0)
        r=y-base
        r-=np.nanmean(r,axis=1,keepdims=True)
        # Same fixed projection across all post-drugs, without any learned direction.
        shared=np.nanmean(r,axis=2)
        raw=np.nan_to_num(y[:,:,c]-base[:,c])
        out=[]
        for fam in ['linear','rbf']:
            k,cross=kernel(x[ids],x[h:h+1],fam)
            kc=k-k.mean(axis=0)[None,:]-k.mean(axis=1)[:,None]+k.mean()
            cc=cross-k.mean(axis=0)[None,:]-cross.mean(axis=1,keepdims=True)+k.mean()
            for alpha in [.03,.3,3.]:
                targets=np.concatenate((raw,np.nan_to_num(shared)),axis=1)
                w=np.linalg.solve(kc+alpha*np.eye(len(ids)),targets-targets.mean(axis=0))
                value=targets.mean(axis=0)+cc@w
                out.append(value.reshape(2,-1)+base[:,c])
        # Permit explicit shrinkage to the training-only shared ranking.
        out.append(np.stack((base[:,c],base[:,c])))
        return np.stack(out)

    def extra(self,h,c):
        others=tuple(int(a) for a in self.universe if np.isfinite(self.features(c)[a]).all() and a!=h)
        if not np.isfinite(self.features(c)[h]).all():
            return {}
        scores=np.zeros((7,2,2))
        for j in others:
            t=tuple(a for a in others if a!=j); p=self.simple(t,j,c); truth=self.y[j,:,c]
            m=np.isfinite(truth)
            for k in range(7):
                for a in range(2):
                    v=p[k,a]
                    scores[k,a]+=[item(truth,v)['regret'],np.mean((v[m]-truth[m])**2)]
        variants=self.simple(others,h,c)
        return {key:variants[min(range(7),key=lambda k:tuple(scores[k,a])),a] for a,key in enumerate(['raw_direct','uniform_axis'])}


def analyze():
    d=np.load('data.npz'); y=d['y']; x=d['rna']; stored=np.load('predictions.npz')
    result=json.loads(Path('results.json').read_text()); verification={}
    names=d['pats']; e=d['epi']
    for yi,outcome in enumerate(['SBliss','ECGain']):
        for context in ['rna','probes']:
            key=outcome+'_'+context; q=result[key]; source=y[yi]
            cs=Competitor(source,x,context,y[0]); comp={'common':stored[key+'_common']}
            mx=0.; count=0
            for h in cs.universe:
                other=source.copy(); altered_probe=y[0].copy()
                for c in range(5):
                    if not np.isfinite(cs.features(c)[h]).all():
                        continue
                    protected=source.copy(); protected[h]=900+h
                    # Only these two official assays stay visible for this test case.
                    alternate_probes=y[0].copy();alternate_probes[h]=800.+c
                    s=(c+1)%5
                    alternate_probes[h,:2,s]=y[0,h,:2,s]
                    # Retain the structural observation mask controlling train-dev evaluation only.
                    protected[h][~np.isfinite(source[h])]=np.nan
                    test=Task(protected,x,context,alternate_probes)
                    out=test.outer(int(h),c)
                    for k,v in out.items():
                        xp=stored[key+'_'+k][h,:,c]
                        count+=len(v);mx=max(mx,float(np.max(abs(xp-v))))
                    test.predict.cache_clear()
                    for n,v in cs.extra(int(h),c).items():
                        if n not in comp:comp[n]=np.full_like(source,np.nan)
                        comp[n][h,:,c]=v
            cs.simple.cache_clear()
            add=evaluate(source,comp,names,e)
            changes={}
            for comparator in ['common','direct','rank1_swap']:
                p0=stored[key+'_rank1'];p1=stored[key+'_'+comparator]
                p_improved=p_hurt=p_equal=menu_up=menu_dn=menu_tied=0
                patient_delta={}
                for h in cs.universe:
                    ds=[]
                    for c in range(5):
                        t=source[h,:,c]
                        if not np.isfinite(t).all() or not np.isfinite(p0[h,:,c]).all():
                            continue
                        z=item(t,p0[h,:,c])['regret']-item(t,p1[h,:,c])['regret']
                        ds.append(z)
                        menu_up+=z < -1e-10;menu_dn+=z > 1e-10;menu_tied+=abs(z)<=1e-10
                    if ds:
                        z=np.mean(ds);patient_delta[str(names[h])]=float(z)
                        p_improved+=z< -1e-10;p_hurt+=z>1e-10;p_equal+=abs(z)<=1e-10
                changes[comparator]=dict(patient_win_tie_loss=[int(p_improved),int(p_equal),int(p_hurt)],menu_win_tie_loss=[int(menu_up),int(menu_tied),int(menu_dn)],delta=patient_delta)
            compact={n:dict(regret=r['regret'],hit=r['hit']) for n,r in add['scopes']['complete'].items()}
            numeric=[]
            for n,res in q['scopes']['complete'].items():
                bypatient=[]
                for h,patient in enumerate(names):
                    vals=[]
                    for c in range(5):
                        row=stored[key+'_'+n][h,:,c]; target=source[h,:,c]
                        if np.isfinite(row).all() and np.isfinite(target).all():
                            sel=np.flatnonzero(np.abs(row-np.max(row))<=1e-12)
                            vals.append(target.max()-target[sel].mean())
                    if vals:bypatient.append(np.mean(vals))
                numeric.append(abs(np.mean(bypatient)-res['regret']))
            verification[key]=dict(protected_predictions=count,protected_max_error=mx,paired=changes,extra_baselines=compact,regret_recheck_error=max(numeric))
            print(key,count,mx,compact,changes['common']['patient_win_tie_loss'],flush=True)
            assert mx<1e-12 and max(numeric)<1e-12
    Path('verification.json').write_text(json.dumps(verification,indent=2))


if __name__=='__main__':
    analyze()

