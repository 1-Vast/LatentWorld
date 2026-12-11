"""Fit and apply a population-reference plus batch and individual deviation model.
Inputs must be features available at deployment, with an external process-specific
reference. The peer descriptor is computed from other contemporaneous origins.
The candidate output can be inspected before the independent release criterion.
"""
import numpy as np
from scipy.linalg import solve

def _reference(table,context,hour):
 weights=np.where(context[:,None]==table['context'],1.,.08)*np.exp(-3*np.abs(np.log((hour[:,None]+12)/(table['hour']+12))))
 weights/=weights.sum(axis=1,keepdims=True)
 return weights@table['mean'],weights@table['origin'],(weights@table['sd']).clip(.075)

def _linear(x,y,w,alpha):
 scale=np.sqrt(np.average(x*x,axis=0,weights=w)).clip(.025);z=x/scale
 return dict(scale=scale,coef=solve((z.T*w)@z+alpha*np.eye(z.shape[1]),z.T@(w*y),assume_a='pos'))

def _apply(f,x):return (x/f['scale'])@f['coef']

def _table(data,i):
 groups=[i[data['group'][i]==g] for g in sorted(set(data['group'][i]))]
 return dict(context=np.array([data['context'][g[0]] for g in groups]),hour=np.array([data['hour'][g[0]] for g in groups]),mean=np.array([data['y'][g].mean() for g in groups]),sd=np.array([data['y'][g].std() for g in groups]),origin=np.stack([data['peer'][g].mean(0) for g in groups]))

def _fit(data,i):
 context,h,campaign,group,x,peer,y=(data[k][i] for k in ['context','hour','campaign','group','x','peer','y']);table=_table(data,i);n=len(i);weight=np.zeros(n);batch_target=np.zeros(n);within_target=np.zeros(n);db=np.zeros_like(peer);sc=_reference(table,context,h)[2]
 for k in set(campaign):
  mask=campaign==k;held=_table(data,i[~mask]);baseline,ref,_=_reference(held,context[mask],h[mask]);db[mask]=peer[mask]-ref
  for g in set(group[mask]):
   v=mask&(group==g);batch_target[v]=y[v].mean()-baseline[group[mask]==g].mean();within_target[v]=y[v]-y[v].mean();weight[v]=1/(v.sum()*len(set(group[mask])))
 weight/=sc**2;weight*=n/weight.sum();dw=x-peer
 return dict(table=table,batch=_linear(db,batch_target,weight,1800.),within=_linear(np.column_stack([dw,dw**2]),within_target,weight,8.))

def _outputs(f,x,peer,context,hour):
 ref,origin,_=_reference(f['table'],context,hour);db=peer-origin;dw=x-peer
 bp=_apply(f['batch'],db);wp=_apply(f['within'],np.column_stack([dw,dw**2]));support=f['table']['origin'];scale=support.std(0).clip(.08)
 distance=(((peer[:,None,:]-support[None,:,:])/scale)**2).sum(2).min(1)
 return ref,bp/(1+distance),wp

def fit(origin,peer_origin,context,hours,campaign,group,observed_change):
 """Train the frozen estimator on complete development campaigns.
 group identifies a physical cohort under one protocol and one clock; labels are
 never needed at prediction. At least three distinct campaigns enable calibration.
 """
 d={k:np.asarray(v) for k,v in dict(x=origin,peer=peer_origin,context=context,hour=hours,campaign=campaign,group=group,y=observed_change).items()}
 if d['x'].ndim!=2 or d['x'].shape!=d['peer'].shape or len(set(d['campaign']))<3:raise ValueError('Matched feature matrices and at least three training campaigns are required')
 i=np.arange(len(d['x']));f=_fit(d,i);slopes=[]
 for k in sorted(set(d['campaign'])):
  j=i[d['campaign']==k];m,b,w=_outputs(_fit(d,i[d['campaign']!=k]),d['x'][j],d['peer'][j],d['context'][j],d['hour'][j]);v=[]
  for g in sorted(set(d['group'][j])):
   a=d['group'][j]==g;t=d['y'][j][a]-m[a];u=w[a]-w[a].mean();bm=b[a].mean();v.append([bm*t.mean(),bm**2,np.mean(u*(t-t.mean())),np.mean(u*u)])
  q=np.mean(v,axis=0);slopes.append([q[0]/(q[1]+1e-8),q[2]/(q[3]+1e-8)])
 f['gain']=np.array([.07,.18])*(.1+.9*np.clip(np.median(slopes,axis=0),0,1));return f

def predict(fit_state,origin,peer_origin,context,hours,*,validated=False):
 """Return shared reference, two candidate components and the released prediction.
 validated is the independent evaluation decision for this deployment domain.
 """
 if peer_origin is None:
  base=_reference(fit_state['table'],np.asarray(context),np.asarray(hours))[0]
  return dict(reference=base,batch_deviation=np.zeros_like(base),individual_deviation=np.zeros_like(base),candidate=base.copy(),prediction=base.copy())
 base,b,w=_outputs(fit_state,np.asarray(origin),np.asarray(peer_origin),np.asarray(context),np.asarray(hours))
 db=fit_state['gain'][0]*b
 dw=fit_state['gain'][1]*w
 candidate=base+db+dw
 return dict(reference=base,batch_deviation=db,individual_deviation=dw,candidate=candidate,prediction=candidate if validated else base)
