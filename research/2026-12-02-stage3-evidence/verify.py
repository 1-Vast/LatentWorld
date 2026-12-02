"""Check primary source values, denominators, folds, new dev decisions and two previous archives."""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent
P=R/'predictions'
old=Path('/root/autodl-tmp/lcw_three_tests_20261202a')
def read(n):return json.loads((R/(n+'.json')).read_text())
def rm(y,p):return np.linalg.norm(y-p,axis=-1)/np.sqrt(y.shape[-1])
def macro(x,g):return float(np.mean([x[g==v].mean() for v in np.unique(g)]))
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    active=read('active'); a=read('A'); b=read('B')
    traces=[('A%d'%f,z) for f,z in enumerate(active['A']['trace'])]+[('B%d'%f,z) for f,z in enumerate(active['B']['trace'])]+[('C-'+n,active['C'][n]['trace']) for n in ('fac','pdo')]
    min_move=1e30
    for name,log in traces:
        ar=np.load(P/(name+'-active-dev.npz')); y=ar['y'];cur=ar['base']
        def loss(p):
            if name[0]!='C':return rm(y,p).mean()
            i,j=np.triu_indices(len(y),1)
            return np.sqrt(np.square((p-y)[i]-(p-y)[j]).mean())
        assert len(log)==10
        for j,row in enumerate(log,1):
            cand=ar['r%d'%j]
            actual=float(np.max(np.abs(cur-cand)));assert actual>1e-9
            min_move=min(actual,min_move)
            close(actual,row['activity']);close(loss(cur),row['prior']);close(loss(cand),row['loss'])
            assert row['accept']==(loss(cand)<loss(cur)-1e-10)
            if row['accept']:cur=cand
    raw=np.load(R/'inputs/eval-panel.npz'); locations={k:i for i,k in enumerate(raw['clone'])}
    for name,s,t in [('d4',1,2),('d6',3,4)]:
        ar=np.load(P/('A-'+name+'.npz')); ix=[locations[n] for n in ar['ids']]
        assert len(set(ix))==len(ix);close(ar['y'],raw['x'][ix,s]-raw['x'][ix,t])
        for k in a[name]:
            if k in ar and k!='n': close(rm(ar['y'],ar[k]).mean(), a[name][k])
        if name=='d4':
            for f in range(5):
                model=pickle.loads((R/'weights'/('A%d-final.pkl'%f)).read_bytes());tr,dv,te=model[4:7]
                assert not (set(tr)&set(dv) or set(dv)&set(te) or set(te)&set(tr))
    for team in ('A','B'):
        v=np.load(P/(team+'-active.npz'))
        close(rm(v['y'],v['p']).mean(),active[team]['stats']['selected'])
    donors=np.load(old/'donors.npz')
    hold=np.load(P/'B.npz')
    for i,n in enumerate(hold['ids']):
        which=hold['panel'][i]
        def x(s):return donors['x'][(donors['donor']==n)&(donors['action']==s)][0].astype(float)[which]
        acts=b['actions']
        true=np.stack([x(u)-x(v) for j,u in enumerate(acts) for v in acts[j+1:]])
        close(true,hold['y'][i])
    assert len(set(hold['ids']))==12
    for k,v in b['scores'].items():close(rm(hold['y'],hold[k]).mean(),v)
    ac=pd.read_csv(P/'C-active.csv')
    prefixes={}
    for (src,dom,gen),rows in ac.groupby(['train_system','system','gen']):
        tab=pd.read_csv(R/'inputs'/(dom+'.csv'))
        gold=rows.merge(tab,on=['gen','number'],suffixes=('_p','_y'),validate='1:1')
        close(gold.cv_p,gold.cv_y)
        orig=active['C'][src]['eval'][dom+str(gen)]
        p=rows.p.to_numpy();y=rows.cv.to_numpy()
        ii,jj=np.triu_indices(len(p),1)
        dy=y[ii]-y[jj];dp=p[ii]-p[jj]
        close(np.sqrt(((p-y)**2).mean()),orig['rmse']);close(np.sqrt(((dy-dp)**2).mean()),orig['contrast'])
        close(np.where(abs(dp)<=1e-7,.5,dy*dp>0).mean(),orig['pairacc'])
        if dom=='fac':
            for i,j in zip(ii,jj):
                u,v=rows.iloc[i],rows.iloc[j]
                if {u.seq,v.seq}=={'a','b'} and u.t0==v.t0:
                    label=src+'-'+str(gen)+'-'+str(int(u.number))+'-'+str(int(v.number))
                    prefixes[label]=dict(first_hours=int(u.t0)*2,same_slot_durations=bool(u.t1==v.t1),observed=float(u.cv-v.cv),predicted=float(u.p-v.p))
    prior=Path('/root/autodl-tmp/lcw_branch_contrast_20261202/official')
    fr=np.load(prior/'forecasts.npz'); branches={}
    for part in ('test','two_active','external'):
        g=fr[part+'_group'];y=fr[part+'_truth']
        branches[part]={k.removeprefix(part+'_'):macro(rm(y,fr[k]),g) for k in fr.files if k.startswith((part+'_p_',part+'_support_p_other_number'))}
        branches[part]['groups']=len(np.unique(g))
    arms=np.load(prior/'paired-arm-errors.npz'); decomp={}
    for m in ('historical','selected'):
        e=arms[m]-arms['truth'];common=e.mean(1);di=e[:,0]-e[:,1]
        tot=np.mean(e**2,(1,2)); first=np.mean(common**2,1);second=np.mean(di**2,1)
        close(tot,first+second/4)
        decomp[m]=[macro(v,arms['groups']) for v in (tot,first,second)]
    latest=Path('/root/autodl-tmp/lcw_predictive_branches_20261202')
    fresh=np.load(latest/'fresh.npz'); parts={}
    for f in range(4):
        r=np.load(latest/'results'/('oof%d.npz'%f));z=np.load(latest/'results/matched'/('oof%d.npz'%f))
        y=fresh['x'][r['row'],3]-fresh['x'][r['row'],4]; np.testing.assert_allclose(y,r['truth'],atol=2e-6)
        for k in ('pred','base_paired_train_mean'):parts.setdefault(k,[]).extend(rm(r['truth'],r[k]))
        for k in ('rollout','direct'):parts.setdefault(k,[]).extend(rm(z['truth'],z[k]))
    latest_scores={k:float(np.mean(v)) for k,v in parts.items()}
    receipt=dict(active_updates=len(traces)*10,minimum_development_change=min_move,
                 new_counts=dict(early=114,continuation=15,donors=12,schedules=dict(fac=32,pdo=27)),
                 historical=branches,arm_mse=decomp,latest_44_clones=latest_scores,prefix_active=prefixes,
                 sha256={str(p.relative_to(R)):sha(p) for sub in ['inputs','weights','predictions'] for p in sorted((R/sub).glob('*')) if p.is_file()})
    (R/'verification.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))

if __name__=='__main__':main()
