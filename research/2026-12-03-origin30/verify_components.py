import numpy as np,json
from pathlib import Path
p=json.load(open('panel.json'));c=json.load(open('components.json'))
def key(r):return r['plate']+'_'+str(r['dose'])+'_'+str(r['h'])
dk={'change':'m','absolute_middle':'mid_abs','late_velocity':'late'};ks=['origin_density','prior_growth','late_prior_growth','early_prior_growth','curvature','noise'];delta=0;n=0
for name,cs in c['univariate'].items():
 for k,feature in enumerate(ks):
  for z in cs[feature]:
   test=[r for r in p if key(r)==z['group']];h=test[0]['h'];train=[r for r in p if r['split']=='development' and r['h']==h];terms=[]
   for g in sorted(set(map(key,train))):
    rr=[r for r in train if key(r)==g];x=np.array([r['x'][k] for r in rr]);y=np.array([r[dk[name]] for r in rr]);terms.append([np.cov(x,y,ddof=0)[0,1],x.var()])
   num,den=np.mean(terms,axis=0);beta=num/(den+.0001);x=np.array([r['x'][k] for r in test]);y=np.array([r[dk[name]] for r in test]);resid=y-y.mean()-beta*(x-x.mean());r2=1-resid@resid/max(1e-12,np.sum((y-y.mean())**2));delta=max(delta,abs(beta-z['slope']),abs(r2-z['within_r2']));n+=2
assert delta<1e-10
Path('components-verification.json').write_text(json.dumps(dict(checks=n,max_delta=delta),indent=2));print(n,delta)
