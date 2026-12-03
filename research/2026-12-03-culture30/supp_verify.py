from pathlib import Path
import json, glob, numpy as np
from openpyxl import load_workbook
rows=list(load_workbook(glob.glob('supp_tables/*/6D_Incucyte*')[0],read_only=True,data_only=True).active.values)
raw=np.array([[rows[i][j] for j in (6,7,8,9,10,11,18,19,20,24,25,26)] for i in (3,11,19)])
assert [rows[i][2] for i in (3,11,19)]==[0,192,384]
z=np.load('pc9-predictions.npz');q=json.load(open('pc9-scores.json'));assert np.array_equal(raw,np.stack([z[k] for k in ('start','mid','end')]))
yy=np.log1p(raw[2])-np.log1p(raw[0]);tests=z['tests'];xx=yy[tests];n=0;delta=0
def check(a,b):
 global n,delta
 n+=1;delta=max(delta,abs(float(a)-float(b)))
for name,val in q['models'].items():
 p=z[name];errs=[];hits=[];loss=[];abs_hits=[]
 for j,truth in enumerate(xx):
  assert len(set(tests[j]))==4
  for perm in p[j]:
   errs.extend((np.diag(perm)-truth)**2);act=np.argmin(perm.mean(0));hits.append(act==np.argmin(truth));loss.append(truth[act]-min(truth));abs_hits.append(act==np.argmin(raw[2][tests[j]]))
 check(np.mean(errs)**.5,val['rmse']);check(np.mean(hits),val['fold_hit']);check(np.mean(loss),val['mean_regret']);check(np.mean(abs_hits),val['end_confluence_hit'])
assert delta<1e-10
from models import G,S,A,Y
s=np.load('shared-predictions.npz');ss=json.load(open('shared-scores.json'))
for split,res in ss.items():
 for key,val in res.items():
  pred=s[key];ds=[];ed=[];hit=[]
  for group in sorted(set(G[S==split])):
   a=[np.where((S==split)&(G==group)&(A==k))[0] for k in (0,1)]
   if key=='wrong':ds.append(np.mean([np.mean((pred[:,v]-Y[v])**2) for v in a]));continue
   ds.append(np.mean([np.mean((pred[v,k]-Y[v])**2) for k,v in enumerate(a)]));v=np.concatenate(a);effect=np.mean(pred[v,1]-pred[v,0]);obs=np.mean(Y[a[1]])-np.mean(Y[a[0]]);ed.append((effect-obs)**2);hit.append((effect<0)==(obs<0))
  check(np.sqrt(np.mean(ds)),val['rmse'])
  if ed:check(np.sqrt(np.mean(ed)),val['branch_rmse']);check(sum(hit),val['right'])
assert delta<1e-10
Path('supplement-verification.json').write_text(json.dumps(dict(checked=n,max_delta=delta,pc9_raw_values=int(raw.size),folds=len(tests)),indent=2));print(n,delta)
