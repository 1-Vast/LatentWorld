import models as md
from models import *
import collections
ready=json.loads(Path('development.json').read_text());c=ready['best'];idx=np.flatnonzero(np.isin(S,['fit','dev']));b,p,h,heads=train(c,idx)
t,sty,alpha,k=ready['direct']['config'];dx=direct_x(t,A,sty);dh=Fit(dx,Y,idx,alpha,weights(idx,.4),k)
def no_ind(c,a):return design(c,a,b,b)
skiphead=Fit(no_ind(c,A),Y-c['carry']*b[:,0],idx,c['ay'],weights(idx,c['bal']))
ctx=context(c['yt'])
def mean_x(a):return np.column_stack([ctx,cross(a[:,None],ctx)])
common=Fit(mean_x(A),Y,idx,c['ay'],weights(idx,c['bal']))
# A width-matched direct head sees origin features in place of middle innovations; training mid reference is available to both.
z=X.copy();mu=Fit(context(c['mt']),X,idx,c['ar'],weights(idx,c['bal']))(context(c['mt']))
origin=b+(z-mu);oc=Fit(design(c,A,b,origin),Y-c['carry']*origin[:,0],idx,c['ay'],weights(idx,c['bal']))
teacher=Fit(design(c,A,b,M),Y-c['carry']*M[:,0],idx,c['ay'],weights(idx,c['bal']))
def branches(f):return np.stack([f(np.full(N,j)) for j in [0,1]],1)
routes={'world':branches(lambda a:outcome(c,h,a,b,p)), 'direct30':branches(lambda a:dh(direct_x(t,a,sty))), 'direct_width':branches(lambda a:outcome(c,oc,a,b,origin)), 'skip':branches(lambda a:outcome(c,h,a,b,b)), 'refitted_skip':branches(lambda a:outcome(c,skiphead,a,b,b)), 'common':branches(lambda a:common(mean_x(a))), 'measured_restart':branches(lambda a:outcome(c,h,a,b,M)), 'measured_trained':branches(lambda a:outcome(c,teacher,a,b,M))}
rng=np.random.default_rng(884910);perms=[]
for seed in range(48):
 perm=np.arange(N)
 for s in np.unique(S):
  for g in np.unique(G[S==s]):
   for a in [0,1]:
    u=np.flatnonzero((S==s)&(G==g)&(A==a))
    if len(u)<2:continue
    v=rng.permutation(u);perm[v]=np.roll(v,1)
 perms.append(perm)
wrong=[];oraclewrong=[]
for v in perms:
 wrong.append(outcome(c,h,A,b,b+(p-b)[v]));oraclewrong.append(outcome(c,teacher,A,b,b+(M-b)[v]))
wrong=np.stack(wrong);oraclewrong=np.stack(oraclewrong)
def summary(i,routes):
 details=[]
 for g in np.unique(G[i]):
  j=i[G[i]==g];aa=A[j];true=Y[j[aa==1]].mean()-Y[j[aa==0]].mean()
  cts=[len(j[aa==a]) for a in [0,1]];res={}
  for name,yp in routes.items():
   yp=yp[j];f=yp[np.arange(len(j)),aa];eff=(yp[:,1]-yp[:,0]).mean()
   res[name]=dict(mse=float(np.mean([((f[aa==a]-Y[j[aa==a]])**2).mean() for a in [0,1]])),effect=float(eff),contrast_se=float((eff-true)**2),right=bool((eff<0)==(true<0)),regret=float(abs(true)*((eff<0)!=(true<0))))
  # Permutations exchange deviations within the exact observed arm; compare endpoint error per permutation, then average.
  for name,yp in [('wrong',wrong),('wrong_measured',oraclewrong)]:
   res[name]=dict(mse=float(np.mean([((yp[:,j[aa==a]]-Y[j[aa==a]])**2).mean() for a in [0,1]])))
  res['always_repeat']=dict(right=bool(true<0),regret=float(max(0,true)))
  res['always_free']=dict(right=bool(true>=0),regret=float(max(0,-true)))
  # Within each future arm, center measured & estimated first-response to probe preserved culture variation.
  ctr=lambda v:np.concatenate([v[j[aa==a]]-v[j[aa==a]].mean() for a in [0,1]])
  u=ctr(M[:,0]);v=ctr(p[:,0]);midse=float(np.mean((u-v)**2));nullse=float(np.mean(u*u));cov=float(np.mean(u*v))
  details.append(dict(group=g,line=L[j[0]],plate=P[j[0]],hour=float(T[j[0]]),n=cts,actual=float(true),mid_mse=midse,mid_null=nullse,mid_cov=cov,mid_pred_var=float(np.mean(v*v)),models=res))
 names=details[0]['models'];agg={}
 for name in names:
  d=[x['models'][name] for x in details];agg[name]={}
  if 'mse' in d[0]:agg[name]['rmse']=float(np.sqrt(np.mean([k['mse'] for k in d])))
  if 'right' in d[0]:agg[name].update(right=sum(int(k['right']) for k in d),regret=float(np.mean([k['regret'] for k in d])))
  if 'contrast_se' in d[0]:agg[name]['branch_rmse']=float(np.sqrt(np.mean([k['contrast_se'] for k in d])))
 midr=1-sum(x['mid_mse'] for x in details)/sum(x['mid_null'] for x in details)
 co=sum(x['mid_cov'] for x in details)/np.sqrt(sum(x['mid_null'] for x in details)*sum(x['mid_pred_var'] for x in details))
 return dict(n_rows=len(i),n_wells=len(set(W[i])),n_plates=len(set(P[i])),n_contexts=len(details),mid_centered_r2=float(midr),mid_centered_corr=float(co),models=agg,contexts=details)
out={s:summary(np.flatnonzero(S==s),routes) for s in ['internal','external']}
Path('scores.json').write_text(json.dumps(out,indent=2))
np.savez_compressed('predictions.npz',**routes,wrong=wrong,wrong_measured=oraclewrong,perms=perms,mid=p,common_mid=b)
with open('frozen_weights.pkl','wb') as f:pickle.dump(dict(c=c,direct=dh,world=h,first=heads,oracle=teacher,common=common,refitted_skip=skiphead,matched=oc,origin_reference=mu),f)
for s,r in out.items():
 print(s,r['n_contexts'],'mid R2',round(r['mid_centered_r2'],4),'corr',round(r['mid_centered_corr'],4))
 for name,vv in r['models'].items():print(name,*(round(float(x),5) for x in vv.values()))
