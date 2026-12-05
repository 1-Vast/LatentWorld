"""Distinguish predictive utility, effect margins and the decision to change actions."""
from itertools import combinations
from types import SimpleNamespace
import json,sys
import numpy as np
import pandas as pd
from design import fit,metrics,simplex,write
from panels import BUSCH,ORIGIN,busch_data,func_fold
from experiment import OUT,freeze_model

def guard(d,tr,te,rounds):
    truth=d.y[te]; common=d.y[tr].mean(0)
    f=func_fold(d,tr,te);m=fit(f,rounds);row={}
    for name in ['query','forecast']:
        cal=[]
        for h in tr:
            local=tr[tr!=h]
            fold=func_fold(d,local,[h]);model=fit(fold,rounds)
            cal.append(model.predict(fold[name])[0]-d.y[h])
        cal=np.stack(cal);pred=m.predict(f[name])
        scope={'full':[list(range(len(common)))],'two':list(combinations(range(len(common)),2))}
        for menu,sets in scope.items():
            for conf in [.8,.9]:
                score=[]; enacted=[];proposed=[];before=[];raw=[]
                for act in sets:
                    act=np.array(act);bb=act[np.argmax(common[act])]
                    qi=int(np.ceil((len(tr)+1)*conf))
                    radius=np.sort(np.ptp(cal[:,act],axis=1))[qi-1] if qi<=len(tr) else np.inf
                    for t,p in zip(truth,pred):
                        jj=act[np.argmax(p[act])];use=jj!=bb and p[jj]-p[bb]>radius
                        actual=jj if use else bb
                        best=t[act].max()
                        score.append(best-t[actual]);before.append(best-t[bb]);raw.append(best-t[jj])
                        proposed.append(int(jj!=bb));enacted.append(int(use))
                row[f'{name}_{menu}_{conf}']=dict(percentile_index=qi,n_cal=len(tr),finite=bool(qi<=len(tr)),
                   menus=len(score),proposed=sum(proposed),enacted=sum(enacted),regret=float(np.mean(score)),
                   common=float(np.mean(before)),unprotected=float(np.mean(raw)))
    return row

def alk(rounds):
    data=json.load(open(BUSCH/'results/alk.json'))['readings'];groups=['Alectinib','Crizotinib','Lorlatinib']
    actions=['Crizotinib','Alectinib','Ceritinib','Lorlatinib']
    y=np.array([[100-next(r['viability'] for r in data if r['first']==g and r['second']==a) for a in actions] for g in groups])
    names=['GerAlec0','GerCriz0','GerLor0','GH3122p']
    raw=pd.read_csv(BUSCH/'raw/alk_counts.gz',sep='\t',usecols=['Gene_ID',*names]).drop_duplicates('Gene_ID')
    x=raw[names].values.T
    d=SimpleNamespace(y=y,protocol=np.array(groups),delta=x[:3]-x[3],s=np.tile(x[3],(3,1)))
    rows={};arch={};stats={}
    for i,g in enumerate(groups):
        tr=np.setdiff1d(np.arange(3),[i]);te=np.array([i]);f=func_fold(d,tr,te)
        m=fit(f,rounds);freeze_model('alk_'+str(i),m);b=f['base'];h=(np.array(groups)[:,None]==np.array(actions)[None]).astype(float)
        z=h[tr]-h[tr].mean(0);coef=np.sum(z*(y[tr]-b))/np.sum(z*z)
        estimates=dict(common=b,forecast=m.predict(f['forecast'])[0],measured=m.predict(f['query'])[0],direct=b+coef*(h[i]-h[tr].mean(0)))
        rows[g]={k:metrics(y[te],v[None]) for k,v in estimates.items()};arch[g+'_truth']=y[i]
        for k,v in estimates.items():arch[g+'_'+k]=v
    for k in rows[g]:stats[k]={v:float(np.mean([r[k][v] for r in rows.values()])) for v in rows[g][k]}
    np.savez_compressed(OUT/'alk.npz',**arch)
    return dict(metrics=stats,by_group=rows,units=3,actions=4)

def atac():
    z=np.load(ORIGIN/'panels/CellTag.npz');a=np.load(OUT/'atac.npz');ids=z['group'];idx=np.array([np.flatnonzero(ids==g)[0] for g in a['ids']])
    train=(z['split']=='train')&(z['atac_n']>0)
    x=z['x'][train];mu=x.mean(0);pc=np.linalg.svd(x-mu,full_matrices=False)[2][0]
    ref=(x-mu)@pc;held=(z['x'][idx]-mu)@pc
    strata=np.searchsorted(np.quantile(ref,[.25,.5,.75]),held)+4*np.minimum(z['atac_n'][idx],2)
    y=a['truth'];base=a['base'];r=a['correction'];own=a['selected']
    err=lambda t:np.mean((y-t)**2,1)
    delta=err(base)-err(own);rng=np.random.default_rng(9021)
    boot=rng.choice(delta,(10000,len(y))).mean(1)
    idx2=np.arange(len(y));v=[];use=np.array([np.sum(strata==s)>1 for s in strata])
    for i in range(1000):
        pp=idx2.copy()
        for s in np.unique(strata):
            group=rng.permutation(idx2[strata==s]);pp[group]=np.roll(group,1)
        v.append(err(simplex(base+r[pp]))[use].mean())
    return dict(n=int(len(y)),swap_n=int(use.sum()),rmse_own=float(np.sqrt(err(own)[use].mean())),
                rmse_swap=float(np.sqrt(np.mean(v))),mse_gain=float(delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist())

if __name__=='__main__':
    path=json.load(open('lock.json'))['functional'];d,tr,te=busch_data()
    write('decision.json',dict(Busch=guard(d,tr,te,path),H3122=alk(path),ATAC=atac()))

