import csv,json,hashlib,pickle
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
R=list(csv.DictReader(open('rows.csv')))
def col(k,d=str):return np.array([d(r[k]) for r in R])
P=col('plate');T=col('hour',float);A=col('a',int);S=col('split');L=col('line');W=np.char.add(np.char.add(P,'_'),col('well'));G=np.array([p+'_'+str(t) for p,t in zip(P,T)])
X=np.column_stack([col(k,float) for k in ['o','grow','short']]);M=np.column_stack([col(k,float) for k in ['m','mg','ms']]);Y=col('y',float);N=len(Y)
F=np.flatnonzero(S=='fit');V=np.flatnonzero(S=='dev')
Q=np.column_stack([L==v for v in sorted(set(L))]).astype(float)
def cross(x,z):
 return (x[:,:,None]*z[:,None,:]).reshape(len(x),-1)
def context(k):
 t=np.log1p(T/24)[:,None];b=np.concatenate([np.ones_like(t),t]+([t*t] if k>=2 else [])+([np.maximum(t-v,0) for v in [.9,1.6,2.3]] if k>=3 else [])+([np.exp(-((t-v)/.45)**2) for v in [1.,1.8,2.6]] if k>=4 else []),axis=1);return cross(Q,b)
def weights(i,bal):
 n=len(i);w=np.ones(n)
 for g in set(G[i]):
  u=G[i]==g
  for a in [0,1]:
   b=u&(A[i]==a)
   if b.any():w[b]=1/b.sum()
 w=w/w.mean();return (1-bal)+bal*w
class Fit:
 def __init__(self,x,y,i,alpha,w,kernel=0):
  self.mu=np.average(x[i],axis=0,weights=w);self.scale=np.maximum(.035,np.sqrt(np.average((x[i]-self.mu)**2,axis=0,weights=w)));self.y0=np.average(y[i],axis=0,weights=w);xx=(x[i]-self.mu)/self.scale;yy=y[i]-self.y0;ww=np.sqrt(w);self.kernel=kernel
  if kernel:
   self.train=xx;self.coef=solve(np.exp(-kernel*cdist(xx,xx,'sqeuclidean')/xx.shape[1])+np.diag(alpha/w),yy,assume_a='pos')
  else:
   xx=xx*ww[:,None];self.coef=solve(xx.T@xx+alpha*np.eye(xx.shape[1]),xx.T@(yy*ww.reshape((-1,)+(1,)*(yy.ndim-1))),assume_a='pos')
 def __call__(self,x):
  xx=(x-self.mu)/self.scale
  if self.kernel:xx=np.exp(-self.kernel*cdist(xx,self.train,'sqeuclidean')/xx.shape[1])
  return self.y0+xx@self.coef
def first_features(c):
 q=context(c['mt']);xx=X[:,:c['nx']]-np.array([8,.3,.3])[:c['nx']];return q,np.column_stack([q,xx,cross(xx,Q)]+([cross(xx,q)] if c['mx'] else [])+([xx**2] if c['quad'] else []))
def first(c,i,target=M):
 q,x=first_features(c);w=weights(i,c['bal']);return Fit(q,target,i,c['ar'],w),Fit(x,target,i,c['am'],w)
def stage1(c,i,target=M):
 q,x=first_features(c);base,full=first(c,i,target);m0=base(q);pred=full(x);cv=np.zeros_like(M);cv0=cv.copy()
 folds=np.array([int(hashlib.sha256(s.encode()).hexdigest()[:7],16)%3 for s in W])
 for j in range(3):
  tr=i[folds[i]!=j];v=i[folds[i]==j];ref,est=first(c,tr,target);cv0[v]=ref(q[v]);cv[v]=est(x[v])
 return m0,pred,cv0,cv,(base,full)
def design(c,a,m0,p):
 q=context(c['yt']);xx=X[:,:c['ny']]-np.array([8,.3,.3])[:c['ny']];a=np.asarray(a,float).reshape(-1,1);z=(p-m0)[:,:c['nz']];cols=[q,xx,cross(a,q),cross(xx,Q),z,m0[:,:c['nz']]]
 if c['az']:cols.append(a*z)
 if c['ax']:cols.append(a*xx)
 if c['zt']:cols.append(cross(z,Q if c['zt']==1 else q))
 if c['inter']:cols.extend([cross(a*z,Q),cross(a*xx,Q)])
 if c['yx']:cols.append(cross(xx,q))
 return np.column_stack(cols)
def train(c,i):
 m0,p,bv,pv,mweights=stage1(c,i);c0=m0.copy();cp=p.copy();c0[i]=bv[i];cp[i]=pv[i];mix=c['teacher'];cp[i]=(1-mix)*cp[i]+mix*M[i]
 # Reference first-leg update plus an explicitly estimated individual innovation.
 raw=cp[:,0]*c['carry'];z=design(c,A,c0,cp);nf=Fit(z,Y-raw,i,c['ay'],weights(i,c['bal']))
 return m0,p,nf,mweights
def outcome(c,nf,a,b,p):return c['carry']*p[:,0]+nf(design(c,a,b,p))
def metrics(y,i):
 groups=[];dy=[];sy=[]
 for g in np.unique(G[i]):
  v=i[G[i]==g];z=[v[A[v]==a] for a in [0,1]]
  if any(len(t)==0 for t in z):continue
  groups.append(np.mean([np.mean((Y[t]-y[t])**2) for t in z]));dy.append(Y[z[1]].mean()-Y[z[0]].mean());sy.append(y[z[1]].mean()-y[z[0]].mean())
 return float(np.mean(groups)),float(np.mean((np.array(dy)-sy)**2))
def score(y,i):
 u,v=metrics(y,i);return u+.5*v
cfg=dict(mt=2,yt=2,nx=2,ny=2,mx=0,quad=0,am=10.,ar=8.,ay=10.,nz=1,az=1,ax=0,zt=0,inter=0,yx=0,teacher=.15,carry=.6,bal=.4)
updates=[('nx',3),('mt',3),('am',2.),('mx',1),('ar',25.),('quad',1),('mt',4),('am',40.),('ar',2.),('bal',.85),('nz',2),('ny',3),('zt',1),('ax',1),('yt',3),('ay',2.),('inter',1),('nz',3),('yx',1),('zt',2),('teacher',0.),('carry',1.),('teacher',.5),('ay',45.),('yt',4),('carry',.15),('bal',1.),('teacher',.85),('am',.4),('ay',.5)]
def direct_x(t,a,style):
 q=context(t);xx=X-np.array([8,.3,.3]);a=a[:,None];cols=[q,xx,cross(a,q),cross(xx,Q),a*xx]
 if style>=1:cols.append(cross(xx,q))
 if style>=2:cols.extend([cross(a*xx,Q),xx**2])
 return np.column_stack(cols)
direct_grid=[(t,sty,alp,k) for t in [2,3,4] for sty,alp,k in [(0,3,0),(0,30,0),(1,3,0),(1,30,0),(2,3,0),(2,30,0),(0,.1,.25),(0,1,.65),(1,.1,.25),(1,1,.65)]]
def run():
 c=cfg.copy();b,p,h,_=train(c,F);old=outcome(c,h,A,b,p);best=score(old,V);log=[]
 for n,(k,v) in enumerate(updates,1):
  d={**c,k:v};b,p,h,_=train(d,F);pred=outcome(d,h,A,b,p);s=score(pred,V);diff=np.max(abs(old[V]-pred[V]));assert diff>1e-9,(n,k)
  take=bool(s<best-1e-10);log.append(dict(round=n,change=[k,v],previous=best,score=s,delta_prediction=float(diff),keep=take,metrics=metrics(pred,V),config=d))
  if take:c=d;best=s;old=pred
 direct=[]
 for t,sty,a,k in direct_grid:
  x=direct_x(t,A,sty);f=Fit(x,Y,F,a,weights(F,.4),k);res=score(f(x),V);direct.append(dict(config=[t,sty,a,k],score=res))
 freeze=dict(best=c,model=best,direct=min(direct,key=lambda j:j['score']),rounds=log,direct_search=direct)
 Path('development.json').write_text(json.dumps(freeze,indent=2));print('rounds',len(log),'accept',sum(x['keep'] for x in log),'dev',log[0]['previous'],best,'direct',freeze['direct'])
if __name__=='__main__':run()
