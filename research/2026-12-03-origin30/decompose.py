from model import *
from scipy.stats import spearmanr
def fit1(cs,h,k,target):
 ii=train_i(tuple(cs));gg=[grp[g] for g in np.unique(G[ii]) if H[grp[g][0]]==h]
 if not gg:return 0
 num=[];den=[]
 for u in gg:
  x=X[u,k]-X[u,k].mean();y=target[u]-target[u].mean();num.append(np.mean(x*y));den.append(np.mean(x*x))
 return float(np.mean(num)/(np.mean(den)+.0001))
targets={'change':Y,'late_velocity':col('late').astype(float),'absolute_middle':col('mid_abs')}
main=[g for g,j in grp.items() if MATCH[j[0]] and ((P[j[0]] in ('GH1818','GH1825','Yang14d') and H[j[0]]==24) or (P[j[0]]=='Yang14d' and H[j[0]]>300))]
diag={};names=['origin_density','prior_growth','late_prior_growth','early_prior_growth','curvature','noise']
for label,y in targets.items():
 result={}
 for k,name in enumerate(names):
  m=[]
  for g in main:
   j=grp[g];h=H[j[0]];beta=fit1(C,h,k,y);x=X[j,k];meas=y[j]-y[j].mean();pred=beta*(x-x.mean());den=(meas**2).sum();r=float(1-((meas-pred)**2).sum()/max(den,1e-12))
   m.append(dict(group=g,slope=beta,within_r2=r,rho=float(spearmanr(x,y[j]).statistic)))
  result[name]=m
 diag[label]=result
rng=np.random.default_rng(20271);effects=[]
for plate in ('GH1818','GH1825','GH1909'):
 for h in (24.,72.):
  j=np.where((P==plate)&(H==h)&MATCH)[0];v=np.where((P==plate)&(H==h)&(D==0))[0];start=X[:,1];threshold=np.median(start[np.r_[j,v]])
  parts=[u[high] for u in [j,v] for high in (start[u]>threshold,start[u]<=threshold)];sizes=list(map(len,parts));rec=dict(plate=plate,h=h,n=sizes,threshold=float(threshold),treated_minus_vehicle=float(Y[j].mean()-Y[v].mean()))
  if min(sizes)>=2:
   d=lambda a:a[0]-a[1]-a[2]+a[3];obs=[float(Y[u].mean()) for u in parts];boot=[Y[rng.choice(u,(1500,len(u)),replace=True)].mean(1) for u in parts]
   rec.update(interaction=d(obs),ci=np.percentile(d(boot),[2.5,97.5]).tolist())
  effects.append(rec)
Path('components.json').write_text(json.dumps(dict(univariate=diag,matched_vehicle=effects),indent=2))
for label in targets:
 print(label,[(k,[round(z['within_r2'],3) for z in v]) for k,v in diag[label].items()][:3])
print('vehicle',[(x['plate'],x['h'],x['n'],round(x.get('interaction',0),4),x.get('ci')) for x in effects])
