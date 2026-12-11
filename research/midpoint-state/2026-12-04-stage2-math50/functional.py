"""Transfer the locked interaction rule to independently published sequential lung assays."""
from collections import defaultdict
from itertools import combinations
from types import SimpleNamespace
import json,sys
import numpy as np
from design import fit,metrics,raw_ridge,write
from experiment import OUT,fingerprint,freeze_model
from panels import BASE,LUNG,func_fold

def main(lockhash):
    assert fingerprint('lock.json')==lockhash
    path=json.load(open('lock.json'))['functional']
    sys.path.insert(0,str(LUNG))
    from panel import load
    lines,genes,actions,x,par,mid,groups,_=load(LUNG)
    known=np.flatnonzero(np.isfinite(par).all(1)&np.isfinite(mid).all(1))
    vals=defaultdict(list)
    for g,_,_,a,y in groups:
        for k,v in zip(a,y):vals[g,k].append(v)
    tab=np.array([[np.median(vals[g,k]) for k in range(len(actions))] for g in known])
    assert np.isfinite(tab).all()
    d=SimpleNamespace(s=par[known],delta=mid[known]-par[known],y=tab,protocol=np.array(['osi']*len(known)))
    historic=np.load(BASE/'lcw_stage2_core100_20261203/results/predictions.npz')
    outer=list(combinations(range(len(lines)),2)); detail=[];archive={}
    for fi,hold in enumerate(combinations(range(len(known)),2)):
        te=np.array(hold);tr=np.setdiff1d(np.arange(len(known)),te);f=func_fold(d,tr,te)
        m=fit(f,path);freeze_model('lung_'+str(fi),m)
        b=f['base']
        p=m.predict(f['forecast']);obs=m.predict(f['query']);dr=raw_ridge(d.s[tr],d.y[tr],d.s[te])
        k=outer.index(tuple(known[te]))
        for h,u in enumerate(te):
            for gi,(line,_,_,act,y) in enumerate(groups):
                if line!=known[u] or len(act)<2:continue
                strong=historic[f'lung_{k}_{line}_{gi}_shared'][:,0]
                methods=dict(zero=np.zeros(len(act)),simple=b[act],common=strong,
                             direct=dr[h,act],anchored_direct=strong+(dr[h]-b)[act],
                             forecast=strong+(p[h]-b)[act],measured=strong+(obs[h]-b)[act],
                             swap_forecast=strong+(p[1-h]-b)[act],swap_measured=strong+(obs[1-h]-b)[act],
                             simple_forecast=p[h,act],simple_measured=obs[h,act])
                key=f'{fi}_{u}_{gi}'
                archive[key+'_truth']=y
                for name,v in methods.items():
                    archive[key+'_'+name]=v
                    detail.append(dict(fold=fi,origin=lines[line],menu=gi,name=name,**metrics(y[None],v[None])))
    np.savez_compressed(OUT/'lung.npz',**archive)
    by={}
    for name in sorted({r['name'] for r in detail}):
        by[name]={}
        for g in np.array(lines)[known]:
            rows=[r for r in detail if r['name']==name and r['origin']==g]
            by[name][g]={m:float(np.mean([r[m] for r in rows])) for m in ('regret','pair_regret','branch')}
    sums={n:{m:float(np.mean([z[m] for z in v.values()])) for m in next(iter(v.values()))} for n,v in by.items()}
    write('functional.json',dict(lock=lockhash,by_origin=by,means=sums,units=len(known),n_menus=len({r['menu'] for r in detail}),n_folds=len(outer) if len(known)==len(lines) else len(list(combinations(known,2)))))
if __name__=='__main__':main(sys.argv[1])

