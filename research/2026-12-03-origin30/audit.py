import json,hashlib,pickle,io,zipfile,re
from pathlib import Path
from datetime import datetime
from openpyxl import load_workbook
import numpy as np
from model import *
from response_adapter import fit,predict as deploy
z=np.load('frozen-predictions.npz');results=json.load(open('gate.json'));v=dev;f=fit(X[v,:2],Q[v,:2],L[v],H[v],B[v],G[v],Y[v]);pick=np.where((S=='fresh_dose')|(S=='fresh_branch'))[0]
pred=deploy(f,X[pick,:2],Q[pick,:2],L[pick],H[pick],validated=False)
peak=float(np.max(abs(pred['candidate']-z['full'][pick])));assert peak<1e-8,peak
assert np.allclose(pred['prediction'],z['zero'][pick]);assert np.allclose(deploy(f,X[pick,:2],None,L[pick],H[pick])['prediction'],z['zero'][pick]);pickle.dump(f,open('adapter-weights.pkl','wb'))
traces=np.load('trajectories.npz');rawpass=0;maxdiff=0
known={'GH1818':'2018-08-16 14:20','GH1825':'2018-10-28 22:30','GH1909':'2019-04-07 13:15'}
for plate in list(known)+['Yang14d']:
 ind=np.where((P==plate)&MATCH)[0];source=records[ind[0]]['source']
 if plate=='Yang14d':
  pack=zipfile.ZipFile('yang.zip');ws=load_workbook(io.BytesIO(pack.read(source)),read_only=True,data_only=True)['All'];values=list(ws.values);head=values[0][1:];samples=values[1:];times=np.array([row[0] for row in samples])-48.0333;mat=np.array([row[1:] for row in samples],float)
 else:
  it=iter(load_workbook(source,read_only=True,data_only=True).active.values)
  head=next(row[2:] for row in it if row[1]=='Elapsed');samples=[row for row in it if isinstance(row[0],datetime)];st=datetime.fromisoformat(known[plate]);times=np.array([(row[0]-st).total_seconds()/3600 for row in samples]);mat=np.array([row[2:] for row in samples],float)
 names=[re.search(r'\(([A-H]\d+)\)$',s)[1] for s in head]
 for j in ind:
  rr=records[j];k=names.index(rr['well']);i=np.where(times<=0)[0][-1];m=np.where(times<rr['h']-.05)[0][-1];val=np.log1p(mat[m,k])-np.log1p(mat[i,k]);assert rr['last_input']<times[i] and times[m]<rr['h']
  maxdiff=max(maxdiff,abs(val-Y[j]));rawpass+=1
assert maxdiff<1e-12
n=0;delta=0;passed=[]
for t in results['primary']:
 j=np.where((P==t['plate'])&(H==t['h'])&MATCH)[0];y=Y[j];null=z['zero'][j];output=z['full'][j];a=y-y.mean();d=output-output.mean();v=1-((y-output)**2).sum()/((y-null)**2).sum();w=1-((a-d)**2).sum()/(a*a).sum()
 for actual,record in [(v,t['m']['full']['r2']),(w,t['m']['full']['within']),(float(np.sqrt(np.mean((z['swaps'][:,j]-y)**2))),t['swap_rmse'])]:
  n+=1;delta=max(delta,abs(actual-record))
 if t['primary']:passed.append(bool(v>0 and w>0 and t['direction_ok']))
assert bool(all(passed))==results['gate'] and delta<1e-12
# A sealed-label perturbation must leave fitting and forward output untouched.
import model
held=(S!='development');keep=model.Y[held].copy();model.Y[held]=np.linspace(-1e4,1e4,held.sum());model.training_targets.cache_clear();model.reference.cache_clear()
c=json.load(open('development.json'))['best'];b,d,w,_=model.predict(c,tuple(C));leak=float(np.max(abs((b+d+w)[pick]-z['full'][pick])));model.Y[held]=keep;assert leak<1e-10
q=dict(raw_middle_targets=rawpass,max_raw_delta=maxdiff,score_checks=n,max_score_delta=delta,max_independent_module_delta=peak,poisoned_holdout_fit_delta=leak,n_primary=len(passed),n_pass=sum(passed),gate=bool(all(passed)))
Path('verification.json').write_text(json.dumps(q,indent=2));print(q)
