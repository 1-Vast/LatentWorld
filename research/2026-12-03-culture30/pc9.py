import numpy as np, json,glob,itertools,pickle
from openpyxl import load_workbook
from pathlib import Path
def ridge(z,y,i,alpha=1.0):
 mu=z[i].mean(0);sd=z[i].std(0).clip(.12);u=(z[i]-mu)/sd;m=y[i].mean();w=np.linalg.solve(u.T@u+alpha*np.eye(u.shape[1]),u.T@(y[i]-m));return mu,sd,m,w
def out(f,x):mu,sd,m,w=f;return m+(x-mu)/sd@w
def run():
 fn=glob.glob('supp_tables/*/6D_*')[0];sh=list(load_workbook(fn,read_only=True,data_only=True).active.values)
 targets=['Osi ctd.','Osi 9d','Osi→Cdc25i','Osi→Osi/Cdc25i'];c0=[sh[1].index(n) for n in targets];cs=[x+i for x in c0 for i in range(3)];well=[sh[2][x] for x in cs];assert len(set(well))==12
 rr={r[2]:np.array([r[c] for c in cs]) for r in sh[3:] if isinstance(r[2],int)};x=np.log1p(rr[0]);m=np.log1p(rr[192])-x;y=np.log1p(rr[384])-x;a=np.repeat(np.arange(4),3);names=['mean','direct','world','skip','wrong','oracle','oracle_wrong'];ret=[];weights=[]
 for test in itertools.product(*[range(i,i+3) for i in (0,3,6,9)]):
  test=np.array(test);i=np.setdiff1d(np.arange(12),test);f1=ridge(x[:,None],m,i);p=out(f1,x[:,None]);b=np.full(12,m[i].mean());xc=x-x[i].mean()
  # Triangular two-stage system. Train downstream on actual laboratory middle, plus a predictive-residual path retaining origin.
  def mat(act,state,mode):
   h=np.eye(4)[act];s=(state-b)[:,None];return np.column_stack([h,xc,h*xc[:,None]]+([s,h*s] if mode else []))
  direct=ridge(mat(a,b,False),y,i);step=ridge(mat(a,m,True),y-m,i);av=np.array([y[i[a[i]==k]].mean() for k in range(4)])
  def pred(k,n,state):
   act=np.full(12,k)
   if n=='mean':return np.full(12,av[k])
   if n=='direct':return out(direct,mat(act,b,False))
   return state+out(step,mat(act,state,True))
  feat={'world':p,'skip':b,'oracle':m,'direct':b,'mean':b};d={}
  for n in names:
   states=[feat[n]] if n in feat else []
   if not states:
    base=p if n=='wrong' else m
    for kk in (1,2,3):
     z=base.copy();z[test]=base[np.roll(test,kk)];states.append(z)
   yp=np.stack([np.stack([pred(k,n,z)[test] for k in range(4)],axis=1) for z in states])
   d[n]=yp
  weights.append((test,f1,direct,step,av));ret.append((test,d))
 agg={};arr={}
 for n in names:
  pr=np.stack([d[n] for _,d in ret]);arr[n]=pr
  yy=np.stack([y[t] for t,_ in ret]);factual=np.diagonal(pr,axis1=-2,axis2=-1);score=float(np.sqrt(np.mean((factual-yy[:,None,:])**2)))
  standardized=pr.mean(axis=2);pick=standardized.argmin(axis=-1);actual=np.broadcast_to(yy[:,None,:],standardized.shape);reg=np.take_along_axis(actual,pick[:,:,None],axis=2)[:,:,0]-actual.min(axis=2)
  obs=np.stack([rr[384][t] for t,_ in ret]);absolute=np.broadcast_to(obs[:,None,:],standardized.shape)
  pooled_pick=int(standardized.mean(axis=(0,1)).argmin())
  agg[n]=dict(rmse=score,mean_regret=float(reg.mean()),fold_hit=float((pick==actual.argmin(2)).mean()),pooled_action=targets[pooled_pick],end_confluence_hit=float((pick==absolute.argmin(2)).mean()))
 q=dict(wells=well,n_folds=len(ret),arms=targets,observed_mean_log_change=[float(y[a==i].mean()) for i in range(4)],mean_endpoint=[float(rr[384][a==i].mean()) for i in range(4)],models=agg,source=fn)
 np.savez_compressed('pc9-predictions.npz',**arr,tests=np.stack([t for t,_ in ret]),start=rr[0],mid=rr[192],end=rr[384]);Path('pc9-scores.json').write_text(json.dumps(q,indent=2,ensure_ascii=False));pickle.dump(weights,open('pc9-weights.pkl','wb'))
 print('actual',q['observed_mean_log_change'],q['mean_endpoint'])
 for n,v in agg.items():print(n,v)
if __name__=='__main__':run()
