"""Forecast simultaneous combination efficacy from matched monotherapies and baseline expression."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
import sys
sys.path.insert(0,'/root/autodl-tmp/lcw_server_rollout_20261201/deps')
import hashlib,pickle,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

def stable(s):
 return int(hashlib.sha256(str(s).encode()).hexdigest()[:10],16)
def principal(rna, ids, train):
 idx=np.unique(ids[train])
 center=rna[idx].mean(0);sd=rna[idx].std(0)
 Z=(rna-center)/np.maximum(sd,.1)
 _,_,vec=np.linalg.svd(Z[idx],full_matrices=False)
 return Z@vec[:16].T,dict(center=center,sd=sd,vec=vec[:16])
def fit(x,y):
 return HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=15,max_bins=63,min_samples_leaf=22,learning_rate=.09,l2_regularization=4,early_stopping=False,random_state=531,categorical_features=[0,1,2,3,4]).fit(x,y)
def one_fold(frame,train,test,R,ids,features,wrong,folder):
 a=frame.a.values;b=frame.b.values
 y=frame.y.values;P=a+b-a*b;Q=a*(1-b);E=y-b;S=y-P
 assert np.max(abs(E-S-Q))<1e-12
 pc,pca=principal(R,ids,train)
 X=np.column_stack([features,a,b,P,Q,np.log10(frame.concA),np.log10(frame.concB),pc[ids]])
 w=wrong
 # Means are computed on training units only. Shrink pair-dose estimates toward global residual.
 def mean(v):
  tab=pd.DataFrame(dict(k=frame.k[train],v=v[train])).groupby('k').v.mean()
  return frame.k[test].map(tab).fillna(np.mean(v[train])).values
 out=dict(bliss=P[test],pair_mean=mean(y),pair_residual=P[test]+mean(S))
 models={}
 def predict(name,tar):
  m=fit(X[train],tar[train]);models[name]=m; return m.predict(X[test])
 direct=predict('direct',y);res=predict('residual',S);eff=predict('effect',E)
 out.update(direct=direct,residual=P[test]+res,effect=b[test]+eff,two_output=b[test]+(eff+res+Q[test])/2,two_output_wrong=b[test]+(eff+res+w['Q'][test])/2)
 # Q-consistency at inference, using the true measured monotherapies.
 assert np.max(abs(out['two_output'] - ((b[test]+eff)+(P[test]+res))/2))<1e-12
 pos=np.maximum(.10,1-P); neg=np.maximum(.10,P)
 for label,hi,lo in [('headroom',pos,neg),('headroom_wrong',w['pos'],w['neg'])]:
  # Invert sign-specific scaling; no clipping to biological or observed bounds.
  frac=predict(label,S/np.where(S>=0,hi,lo))
  out[label]=P[test]+frac*np.where(frac>=0,hi[test],lo[test])
 symmetric=np.sqrt(pos*neg)
 out['smooth_scale']=P[test]+symmetric[test]*predict('smooth_scale',S/symmetric)
 # Per unordered drug pair and concentration, RBF correction of Bliss with single effects and RNA PCs.
 # One orientation per physical target is sufficient to fit. Both roles receive the same answer.
 ref=frame.A.values<frame.B.values
 ka=frame.k.to_numpy(); stores={}
 kernel_pred=np.empty(len(test));index=pd.Series(np.arange(len(test)),index=test)
 for key in np.unique(ka[test]):
  tr=train[(ka[train]==key)&ref[train]]; te=test[ka[test]==key]
  if len(tr)<4:kernel_pred[index.loc[te]]=P[te];continue
  # Construct features in fixed compound order.
  stats=np.column_stack([np.where(ref,a,b),np.where(ref,b,a),P,np.minimum(a,b),np.maximum(a,b),pc[ids]])
  mu=stats[tr].mean(0); sd=np.maximum(stats[tr].std(0),.05)
  z=(stats-mu)/sd;z[:,5:]*=.22
  ds=cdist(z[tr],z[tr],'sqeuclidean'); h=max(.1,np.median(ds))
  K=np.exp(-ds/(2*h)); kt=np.exp(-cdist(z[te],z[tr],'sqeuclidean')/(2*h))
  avg=S[tr].mean();coef=np.linalg.solve(K+np.eye(len(tr))*.5,S[tr]-avg)
  kernel_pred[index.loc[te]]=P[te]+avg+kt@coef
  stores[key]=(tr,mu,sd,h,avg,coef)
 out['kernel']=kernel_pred
 out['direct_ensemble']=(direct+out['residual']+kernel_pred)/3
 with open(folder,'wb') as f:pickle.dump((models,stores,pca),f)
 return out
def load_data():
 f=pd.read_pickle('panel.pkl').sort_values(['sidm','A','B','dose','concA','concB']).reset_index(drop=True)
 f['pair']=['|'.join(sorted([a,b])) for a,b in zip(f.A,f.B)]
 f['k']=['|'.join([p,d,format(c1,'.8g'),format(c2,'.8g')]) for p,d,c1,c2 in zip(f.pair,f.dose,np.where(f.A<f.B,f.concA,f.concB),np.where(f.A<f.B,f.concB,f.concA))]
 rr=np.load('rna.npz'); ids=pd.Series(np.arange(len(rr['names'])),index=rr['names']).loc[f.depmap].values
 features=np.column_stack([pd.Categorical(f[col]).codes for col in ['A','B','pair','dose','tissue']])
 wrong={}
 a=f.a.to_numpy();b=f.b.to_numpy();p=a+b-a*b
 # Cyclic label permutation performed in the deployment menu, using single drugs alone.
 shuffled=np.arange(len(f))
 for _,ix in f.groupby(['sidm','dose','A','concA']).groups.items():
  ix=np.asarray(ix);shuffled[ix]=np.roll(ix,1)
 for tag,col in [('Q',a*(1-b)),('pos',np.maximum(.1,1-p)),('neg',np.maximum(.1,p))]:wrong[tag]=col[shuffled]
 return f,rr['values'],ids,features,wrong
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--scheme',choices=['patient','tissue'],required=True);parser.add_argument('--fold',type=int);parser.add_argument('--output',default='fits');parser.add_argument('--poison',action='store_true');args=parser.parse_args()
 f,R,ids,X,wrong=load_data();out=Path(args.output);out.mkdir(exist_ok=True)
 groups=f[args.scheme].values
 for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(f,groups=groups)):
  if args.fold is not None and args.fold!=fold:continue
  tr=tr[~f.loc[tr,'patient'].isin(f.loc[te,'patient']).values]
  assert not set(f.patient.iloc[tr])&set(f.patient.iloc[te])
  v=f.copy()
  if args.poison:v.loc[te,'y']=np.random.default_rng(101).normal(size=len(te))
  name=args.scheme+str(fold)
  pred=one_fold(v,tr,te,R,ids,X,wrong,out/(name+'.pkl'))
  assert all(np.isfinite(z).all() for z in pred.values())
  np.savez_compressed(out/(name+'.npz'),train=tr,test=te,**pred)
  print(name,len(tr),len(te),'complete',flush=True)
if __name__=='__main__':main()
