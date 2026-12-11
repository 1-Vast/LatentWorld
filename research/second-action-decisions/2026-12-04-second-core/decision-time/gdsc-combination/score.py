"""Recompute each drug choice and paired group interval, without consulting training weights."""
from pathlib import Path
import sys,json
from collections import defaultdict
import pandas as pd
import numpy as np

def score(path='fits'):
 f=pd.read_pickle('panel.pkl').sort_values(['sidm','A','B','dose','concA','concB']).reset_index(drop=True)
 info={};out={}
 for scheme in ('patient','tissue'):
  o=f.copy(); cover=np.zeros(len(f),int)
  for k in range(5):
   v=np.load(Path(path)/(scheme+str(k)+'.npz')); idx=v['test']; cover[idx]+=1
   assert not set(f.loc[idx,'patient'])&set(f.loc[v['train'],'patient'])
   if scheme=='tissue':assert not set(f.loc[idx,'tissue'])&set(f.loc[v['train'],'tissue'])
   methods=[m for m in v.files if m not in ('train','test')]
   for m in methods:o.loc[idx,m]=v[m]
  assert np.all(cover==1)
  for dose in ['D4','D3','D5']:
   g=o[o.dose==dose]
   rows=[]; supports=[]
   for key,k in g.groupby(['patient','sidm','tissue','A','concA']):
    # A dose code occasionally denotes unequal physical concentrations; each partner then
    # counts as a distinct action only if there is one dose per partner in that menu.
    if k.B.duplicated().any() or len(k)<3:continue
    hi=k.y.max();tr=[*key]
    supports.append(dict(n=len(k),chance=hi-k.y.mean()))
    z=dict(zip(['patient','sidm','tissue','anchor','conc'],tr))
    for m in methods:
     top=k[k[m]==k[m].max()]
     z[m]=float(hi-top.y.mean())
     z[m+'_hit']=float(np.mean(top.y==hi))
    rows.append(z)
   tab=pd.DataFrame(rows)
   assert len(tab)>0
   c=tab.groupby('patient')[[*methods,*[m+'_hit' for m in methods]]].mean()
   methods_summary={m:dict(rmse=float(np.sqrt(np.mean((g.y-g[m])**2))),regret=float(c[m].mean()),hit=float(c[m+'_hit'].mean())) for m in methods}
   row=dict(patients=len(c),tissues=tab.tissue.nunique(),menus=len(tab),min_options=min(i['n'] for i in supports),max_options=max(i['n'] for i in supports),mean_chance_menu=float(np.mean([i['chance'] for i in supports])),scores=methods_summary)
   base='direct_ensemble'; cols=['headroom','headroom_wrong','two_output','two_output_wrong','direct_ensemble','smooth_scale','residual','direct','kernel','pair_mean','bliss']
   t=tab.groupby(['tissue','patient'])[cols].mean().reset_index()
   level='tissue' if scheme=='tissue' else 'patient'
   tt=t.groupby(level)[cols].mean()
   rng=np.random.default_rng(20241201)
   boot=rng.integers(len(tt),size=(6000,len(tt)))
   for m,n in [('headroom',base),('headroom','headroom_wrong'),('headroom','smooth_scale'),('headroom','residual'),('two_output',base),('two_output','direct'),('two_output','residual'),('two_output','two_output_wrong')]:
    diff=(tt[m]-tt[n]).values
    pr=np.quantile(diff[boot].mean(1),[.025,.975])
    row.setdefault('paired',{})[m+'_minus_'+n]=[float(diff.mean()),*map(float,pr),int((diff < -1e-12).sum()),int((diff > 1e-12).sum()),len(tt)]
   info[scheme+'_'+dose]=row
   tab.to_pickle(Path(path)/('menus-'+scheme+dose+'.pkl'))
  o.to_pickle(Path(path)/('held-'+scheme+'.pkl'))
 Path('results.json').write_text(json.dumps(info,indent=2,allow_nan=False))
 for s in ('patient','tissue'):
  x=info[s+'_D4'];print(s,x['patients'],x['tissues'],x['menus'],[(k,round(v['regret'],5),round(v['hit'],3),round(v['rmse'],4)) for k,v in x['scores'].items()],flush=True)
if __name__=='__main__':score()
