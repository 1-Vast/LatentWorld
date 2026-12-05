"""Archive parameterized four-probe models, then independently replay held RNA and assays."""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from run import eligible,read,reference


def rna_design(x,tr,te):
    center=x[tr].mean(0);sd=np.maximum(x[tr].std(0),.05);a=(x[tr]-center)/sd;q=(x[te]-center)/sd
    return a@a.T/a.shape[1],q@a.T/a.shape[1],center,sd,a


def archive(s):
    d=read(s);out=Path('weights');out.mkdir(exist_ok=True);z=np.load('locked/'+s+'-forecast.npz');settings=json.load(open('locked/'+s+'-fit.json'));maxerr=0.
    for k,(train,test) in enumerate(d['folds']):
        head=str(k)+'/';p=z[head+'pool'];q=z[head+'menu'];act=np.r_[p,q];tr=eligible(d,train,p,q);te=z[head+'test'];info=settings[str(k)];selected=np.array([list(d['act'][p]).index(item) for item in info['picks']['cost']]);lam=info['settings']['cost-4']['assimilated']
        x=d['x'].astype(float);K,C,xc,xs,xa=rna_design(x,tr,te);st=d['stage'];levels=np.unique(st[tr]);yy=d['y'][:,act];means=np.stack([np.nanmean(yy[tr[st[tr]==l]],axis=0) for l in levels]);sttr=np.searchsorted(levels,st[tr]);stte=np.searchsorted(levels,st[te]);params=dict(genes_mean=xc,genes_scale=xs,train_centered_start=xa,actions=d['act'][act],levels=levels,response_level_mean=means,probe_index=selected,lambda_probe=lam,train_units=d['ids'][tr])
        if d['m'] is not None:
            mid=d['m'].astype(float);mus=np.stack([mid[tr[st[tr]==l]].mean(0) for l in levels]); w=solve(K+np.eye(len(K)),mid[tr]-mus[sttr],assume_a='pos');ma=mus[sttr]+K@w;mq=mus[stte]+C@w;m=np.r_[ma,mq];km,cm,c,sd,mt=rna_design(m,np.arange(len(tr)),len(tr)+np.arange(len(te)));K,C=(K+km)*.5,(C+cm)*.5;params.update(mid_level_mean=mus,mid_coef=w,mid_center=c,mid_scale=sd,train_centered_mid=mt)
        y=yy[tr]-means[sttr]; err=np.full_like(y,np.nan);alpha=np.zeros_like(y)
        for g,v in enumerate(y.T):
            seen=np.where(np.isfinite(v))[0];inv=np.linalg.inv(K[np.ix_(seen,seen)]+np.eye(len(seen)));alpha[seen,g]=inv@v[seen];err[seen,g]=alpha[seen,g]/np.diag(inv)
        ep=err[:,selected];scale=np.maximum(np.sqrt((ep**2).mean(0)),1e-7);ex=ep/scale;coef=np.empty((4,len(q)))
        for j,v in enumerate(err[:,12:].T):
            ok=np.isfinite(v);a=ex[ok];coef[:,j]=np.linalg.solve(a.T@a+len(a)*lam*np.eye(4),a.T@v[ok]);
        params.update(response_coef=alpha,probe_scale=scale,probe_coef=coef)
        fp=out/(s+str(k)+'.npz');np.savez_compressed(fp,**params)
        weights=np.load(fp);sz=(x[te]-weights['genes_mean'])/weights['genes_scale'];kern=sz@weights['train_centered_start'].T/sz.shape[1]
        if 'mid_coef' in weights:
            mid=weights['mid_level_mean'][stte]+kern@weights['mid_coef'];m=(mid-weights['mid_center'])/weights['mid_scale'];kern=.5*(kern+m@weights['train_centered_mid'].T/m.shape[1]);
        forecast=weights['response_level_mean'][stte]+kern@weights['response_coef'];sel=weights['probe_index']
        for r in range(1 if d['rep'] is None else 3):
            obs=yy[te][:,sel] if d['rep'] is None else d['rep'][te][:,p[sel],r];pred=forecast[:,12:]+((obs-forecast[:,sel])/weights['probe_scale'])@weights['probe_coef'];maxerr=max(maxerr,float(abs(pred-z[head+'cost-4-assimilated-'+str(r)]).max()))
    assert maxerr<2e-6,(s,maxerr)
    return maxerr


if __name__=='__main__':
    result={n:archive(n) for n in ['aml','gdsc','chla']};print(result);Path('weights/verification.json').write_text(json.dumps(result,indent=2))
