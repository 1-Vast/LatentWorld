import json
from pathlib import Path
from models import *
z=np.load('predictions.npz');pred=z['world'];ds={};rng=np.random.default_rng(189)
for s in ['internal','external']:
 stats=[]
 for g in np.unique(G[S==s]):
  j=np.flatnonzero((S==s)&(G==g));arms=[j[A[j]==a] for a in [0,1]];diff=lambda v,i:float(v[i[1]].mean()-v[i[0]].mean())
  effect=diff(Y,arms);pre=diff(M[:,0],arms);growth=diff(Y-M[:,0],arms);boot=[]
  for h in range(1000):
   groups=[rng.choice(a,len(a),replace=True) for a in arms];boot.append(diff(Y-M[:,0],groups))
  stats.append(dict(group=g,origin_diff=diff(X[:,0],arms),prior_growth_diff=pre,full=effect,post_branch=growth,post_ci=np.percentile(boot,[2.5,97.5]).tolist(),world=float(np.mean(pred[j,1]-pred[j,0]))))
 ds[s]=stats
Path('post_branch.json').write_text(json.dumps(ds,indent=2));print(ds['external'])
