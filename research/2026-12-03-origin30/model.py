from pathlib import Path
import json,hashlib,pickle
from functools import lru_cache
import numpy as np
from scipy.linalg import solve
records=json.loads(Path('panel.json').read_text());N=len(records)
def col(k):return np.array([r[k] for r in records])
X=col('x');Q=col('peer');Y=col('m');H=col('h');L=col('line');B=col('batch');P=col('plate');D=col('dose');S=col('split');MATCH=D==col('ref_dose')
G=np.array([r['plate']+'_'+str(r['dose'])+'_'+str(r['h']) for r in records]);C=sorted(set(B[S=='development']));dev=np.flatnonzero(S=='development')
grp={g:np.flatnonzero(G==g) for g in np.unique(G)}
rows=np.array([v[0] for v in grp.values()]);idxg={g:i for i,g in enumerate(grp)};gi=np.array([idxg[g] for g in G]);Z=np.column_stack([Q[:,0],Q[:,1],Q[:,2],Q[:,3],Q[:,4],Q[:,5]]);Zg=np.array([Z[u].mean(0) for u in grp.values()])
# Only input-side cohort descriptors are computed globally. Training targets below are indexed strictly by train batch.
def train_i(cs):return np.flatnonzero(np.isin(B,cs)&(S=='development'))
def rk(ln,h,lines,hs):
 return (np.where(lines==ln,1.,.08)*np.exp(-3*np.abs(np.log((hs+12)/(h+12)))))
@lru_cache(None)
def reference(cs):
 i=train_i(cs);gs=np.unique(gi[i]);grows=rows[gs];ls=L[grows];hs=H[grows]
 means=np.array([Y[grp[G[rows[g]]]].mean() for g in gs]);sg=np.array([Y[grp[G[rows[g]]]].std() for g in gs])
 ww=np.row_stack([rk(l,h,ls,hs) for l,h in zip(L[rows],H[rows])]);ww/=ww.sum(1,keepdims=True)
 return (ww@means)[gi],(ww@Zg[gs])[gi],(ww@sg)[gi].clip(.075)
def features(c,dx,which):
 sel=[0,1] + ([2,3] if c['feat']>=1 else [])+([4,5] if c['feat']>=2 else [])
 s=dx[:,sel];q=[s]
 if c['time']:q.append(s*np.log1p(H[:,None]/48))
 if c['cell']:q.extend([s*(L==l)[:,None] for l in sorted(set(L))])
 if c['nonlin'] and which=='w':q.append(s**2)
 return np.column_stack(q)
def linear(x,target,i,ww,alpha):
 sc=np.sqrt(np.average(x[i]**2,axis=0,weights=ww)).clip(.025);xx=x[i]/sc;co=solve((xx.T*ww)@xx+alpha*np.eye(xx.shape[1]),xx.T@(ww*target[i]),assume_a='pos');return x/sc@co,dict(co=co,scale=sc)
@lru_cache(None)
def training_targets(cs):
 tr=train_i(cs);target=np.zeros(N);ww=np.zeros(N);obs=np.zeros(N);gmean=np.zeros(N)
 for b in cs:
  j=tr[B[tr]==b];base=reference(tuple(k for k in cs if k!=b))[0];target[j]=Y[j]-base[j]
  for g in np.unique(G[j]):
   jj=j[G[j]==g];gmean[jj]=Y[jj].mean();obs[jj]=target[jj].mean();ww[jj]=1/(len(jj)*len(np.unique(G[j])))
 return tr,ww,obs,Y-gmean
def core(c,cs):
 base,ref,scale=reference(cs);tr,w,bt,wt=training_targets(cs);xd=Z-ref
 # Remove the held-in cohort from its training reference as well.
 for b in cs:
  j=tr[B[tr]==b];xd[j]=Z[j]-reference(tuple(k for k in cs if k!=b))[1][j]
 xw=X[:,:6]-Z;xb=features(c,xd,'b');xw=features(c,xw,'w');w2=w[tr].copy()
 if c['relweight']:w2=w2/(scale[tr]**c['relweight'])
 w2*=len(tr)/w2.sum()
 wp,wpar=linear(xw,wt,tr,w2,c['aw']);bp,bpar=linear(xb,bt,tr,w2,c['ab'])
 if c['clip']:
  a=c['clip']*scale;wp=np.clip(wp,-a,a);bp=np.clip(bp,-a,a)
 if c['support']:
  trq=Zg[np.unique(gi[tr])];zz=(Z[:,[0,1]]-np.median(trq[:,[0,1]],axis=0))/np.std(trq[:,[0,1]],axis=0).clip(.08);fitq=(trq[:,[0,1]]-np.median(trq[:,[0,1]],axis=0))/np.std(trq[:,[0,1]],axis=0).clip(.08);dist=np.sqrt(((zz[:,None]-fitq[None,:])**2).sum(2).min(1));bp*=1/(1+c['support']*dist**2)
 return base,bp,wp,dict(within=wpar,between=bpar,batches=cs,ref=ref,scale=scale)
def predict(c,cs):
 base,b,w,par=core(c,cs);gain=np.array([c['gb'],c['gw']])
 if c['cal']>0:
  slopes=[]
  for box in cs:
   k=tuple(t for t in cs if t!=box);m,bh,wh,_=core(c,k);j=train_i((box,));pair=[]
   for g in np.unique(G[j]):
    ix=j[G[j]==g];f=Y[ix]-m[ix];bw=bh[ix].mean();wv=wh[ix]-wh[ix].mean();tv=f-f.mean()
    pair.append([bw*f.mean(),bw*bw,np.mean(wv*tv),np.mean(wv*wv)])
   u=np.mean(pair,axis=0);slopes.append([u[0]/(u[1]+1e-8),u[2]/(u[3]+1e-8)])
  conserv=np.clip(np.quantile(slopes,c['quant'],axis=0),0,1)
  gain*=1-c['cal']+c['cal']*conserv
 par['gain']=gain;return base,gain[0]*b,gain[1]*w,par
cfg=dict(feat=0,time=0,cell=0,nonlin=0,aw=40.,ab=80.,clip=0.,support=0.,relweight=0.,gb=.4,gw=.7,cal=0.,quant=.5)
steps=[('feat',1),('aw',180.),('gb',.15),('time',1),('ab',500.),('clip',2.),('gw',.35),('cell',1),('feat',2),('support',1.),('cal',.45),('nonlin',1),('aw',8.),('gb',.07),('relweight',1.),('clip',1.),('gw',1.),('cal',.75),('ab',1800.),('quant',.30),('support',3.),('gw',.18),('ab',220.),('aw',500.),('relweight',2.),('gb',.025),('clip',.5),('cal',.9),('aw',80.),('gw',.52)]
def stats(y,base,pred):
 d=y-base;pn=pred-base;cm=y-y.mean();pc=pred-pred.mean()
 return dict(zmse=float(np.mean(d**2)),mse=float(np.mean((y-pred)**2)),r2=float(1-np.sum((y-pred)**2)/max(1e-12,np.sum(d**2))),within=float(1-np.sum((cm-pc)**2)/max(1e-12,np.sum(cm**2))),measured=float(d.mean()),predicted=float(pn.mean()))
def cv(c):
 out=np.zeros((N,3));loss=[]
 for b in C:
  cs=tuple(t for t in C if t!=b);u,v,w,_=predict(c,cs);i=train_i((b,));out[i]=np.column_stack([u[i],v[i],w[i]]);ng=[]
  for g in np.unique(G[i]):
   j=grp[g];z=stats(Y[j],u[j],(u+v+w)[j]);sg=reference(cs)[2][j].mean();ng.append((z['mse']-z['zmse'])/(sg**2+.04)+.3*(-z['within']))
  loss.append(np.mean(ng))
 return float(.75*np.mean(loss)+.25*np.quantile(loss,.8)),out,np.array(loss)
def run():
 c=cfg.copy();s,prev,l=cv(c);log=[];alternative=[('gb',.31),('gw',.63),('aw',23.),('ab',61.),('clip',1.45),('gb',.87),('gw',.42)]
 for n,(k,v) in enumerate(steps,1):
  for key,value in [(k,v)]+alternative:
   dd={**c,key:value};sc,npred,loss=cv(dd);change=float(np.max(abs((npred-prev)[dev].sum(1))))
   if change>1e-9:break
  assert change>1e-9
  take=sc<s-1e-9;log.append(dict(round=n,proposed=[k,v],evaluated=[key,value],previous=s,score=sc,retain=take,batch_losses=loss.tolist(),max_prediction_change=change,config=dd))
  if take:c=dd;s=sc;prev=npred
 Path('development.json').write_text(json.dumps(dict(rounds=log,best=c,score=s,batches=C),indent=2));np.savez_compressed('dev-predictions.npz',estimate=prev,rows=dev)
 print('n',len(log),'accepted',sum(x['retain'] for x in log),'score',log[0]['previous'],s,c,flush=True)
if __name__=='__main__':run()
