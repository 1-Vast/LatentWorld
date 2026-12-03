import csv,json,hashlib,itertools,collections
from pathlib import Path
from datetime import datetime
from openpyxl import load_workbook
import numpy as np
raw=json.load(open('samples.json'));rows=list(csv.DictReader(open('rows.csv')));saved=np.load('predictions.npz');sres=json.load(open('scores.json'))
tree=json.load(open('howard-tree.json'));spec={x['path']:x for x in tree['tree'] if x['type']=='blob'}
hashes={}
for f in Path('howard/Raw Data').glob('*.xlsx'):
 b=f.read_bytes();assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==spec['Raw Data/'+f.name]['sha'];hashes[f.name]=hashlib.sha256(b).hexdigest()
byfile=collections.defaultdict(list)
for i,r in enumerate(raw):byfile[r['file']].append((i,r))
y=np.empty(len(raw));m=y.copy();maxraw=0
for f,rs in byfile.items():
 it=iter(load_workbook(Path('howard/Raw Data')/f,read_only=True,data_only=True).active.values)
 for row in it:
  if str(row[1]).lower()=='elapsed':break
 keys=[str(z).split('(')[-1].rstrip(')') for z in row[2:]];times={r[0].isoformat():r[2:] for r in it if isinstance(r[0],datetime)}
 for i,r in rs:
  n=keys.index(r['well']);start,mid,stop=[times[r[k+'_iso']][n] for k in ('origin','middle','end')]
  assert start==r['origin'] and mid==r['middle'] and stop==r['end'];y[i]=np.log1p(stop)-np.log1p(start);m[i]=np.log1p(mid)-np.log1p(start);maxraw=max(maxraw,abs(y[i]-float(rows[i]['y'])),abs(m[i]-float(rows[i]['m'])))
W=[(r['plate'],r['well']) for r in rows];sp=[r['split'] for r in rows];assert all(len({sp[i] for i,w in enumerate(W) if w==key})==1 for key in set(W))
tt=np.array([float(r['hour']) for r in rows]);pp=np.array([r['plate'] for r in rows]);aa=np.array([int(r['a']) for r in rows]);sp=np.array(sp)
for v in saved['perms']:
 assert np.all(sp[v]==sp) and np.all(pp[v]==pp) and np.all(aa[v]==aa) and np.all(tt[v]==tt) and np.all(v!=np.arange(len(v)))
greatest=0;nmetrics=0
def eq(x,y):
 global nmetrics,greatest
 nmetrics+=1;greatest=max(greatest,abs(float(x)-float(y)))
rng=np.random.default_rng(991);boot=[]
for s,observed in sres.items():
 for ctx in observed['contexts']:
  inds=np.flatnonzero((sp==s)&(pp==ctx['plate'])&(tt==ctx['hour']));sets=[inds[aa[inds]==z] for z in (0,1)]
  arm=np.array([y[j].mean() for j in sets]);effect=arm[1]-arm[0];eq(effect,ctx['actual']);b=[]
  for _ in range(1000):
   v=[rng.choice(j,len(j),replace=True) for j in sets];b.append(y[v[1]].mean()-y[v[0]].mean())
  boot.append(dict(split=s,group=ctx['group'],actual=effect,well_resampling_95=np.percentile(b,[2.5,97.5]).tolist(),arm_counts=[len(j) for j in sets]))
  for n,record in ctx['models'].items():
   if n.startswith('always'):continue
   pred=saved[n]
   if n.startswith('wrong'):eq(np.mean([np.mean(np.square(pred[:,j]-y[j])) for j in sets]),record['mse']);continue
   eq(np.mean([np.mean(np.square(pred[j,k]-y[j])) for k,j in enumerate(sets)]),record['mse']);effecthat=np.mean(pred[inds,1]-pred[inds,0]);eq(effecthat,record['effect']);eq((effect-effecthat)**2,record['contrast_se']);eq(int((effect<0)==(effecthat<0)),record['right'])
 for n,r in observed['models'].items():
  rr=[x['models'][n] for x in observed['contexts']]
  if 'rmse' in r:eq(np.sqrt(np.mean([z['mse'] for z in rr])),r['rmse'])
  if 'branch_rmse' in r:eq(np.sqrt(np.mean([z['contrast_se'] for z in rr])),r['branch_rmse'])
  if 'right' in r:eq(sum(z['right'] for z in rr),r['right']);eq(np.mean([z['regret'] for z in rr]),r['regret'])
assert greatest<1e-10 and maxraw<1e-10
report=dict(verified_numeric=nmetrics,max_score_delta=greatest,max_raw_delta=maxraw,raw_rows=len(raw),unique_wells=len(set(W)),sha256=hashes,external_arm_uncertainty=[r for r in boot if r['split']=='external'])
Path('verification.json').write_text(json.dumps(report,indent=2));Path('arm_uncertainty.json').write_text(json.dumps(boot,indent=2));print(nmetrics,greatest,maxraw,len(set(W)),report['external_arm_uncertainty'])
