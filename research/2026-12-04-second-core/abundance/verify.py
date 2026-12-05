"""Independently evaluate NB/gamma reading, capture dependence, blind prediction and leakage."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import nbinom,poisson
from scipy.special import logsumexp
from model import Study
from priors import branching


def run(name):
    st=Study(name+'.npz');pred=dict(np.load(name+'-pred.npz'));s=np.load(name+'-prior-pred.npz')
    y1,y2=st.n[:,1:].T;groups=st.b if st.external else st.u
    def avg(x,mask=None):
        if mask is None:mask=np.ones(len(x),bool)
        return float(np.mean([x[(groups==g)&mask].mean() for g in sorted(set(groups[mask]))]))
    def dm(y,m,k):return nbinom.logpmf(y,k,k/(k+m))
    def mix(a,b,w):
        with np.errstate(divide='ignore'):
            return np.logaddexp(a+np.log(w),b+np.log1p(-w))
    maxerr=0.; updated={}; poison=0.;cases=0
    for key,values in pred.items():
        if not key.startswith('parameters_'):continue
        key=key.removeprefix('parameters_')
        m,m2,k,k2,r,pi,branch=values.T;m=m/(1-pi);m2=m2/(1-pi)
        p1=dm(y1,m,k);p2=dm(y2,m2,k2)
        post=dm(y2,m2*(k+y1)/(k+m),k+y1)
        c=mix(post,p2,r)
        b=(k+y1)/(k+m);use=branch.astype(bool)
        c[use]=dm(y2[use],m2[use]*b[use],(k2*b)[use])
        joint=mix(np.where((y1+y2)==0,0.,-np.inf),p1+c,pi)
        p1=mix(np.where(y1==0,0.,-np.inf),p1,pi)
        loss=np.stack([-joint,p1-joint],1)
        keep=np.isfinite(loss)
        assert np.sum(~keep)<max(1,.003*keep.size)
        maxerr=max(maxerr,float(np.max(abs(loss[keep]-pred['scores_'+key][keep]))))
        if not use.any():
            p2=mix(np.where(y2==0,0.,-np.inf),mix(dm(y2,m2,k),p2,r),pi)
            updated[key]=dict(open_terminal=avg(-p2),restart_terminal=avg(pred['scores_'+key][:,1]))
    result=json.loads(Path(name+'-scores.json').read_text()); rows=np.arange(len(y1))
    for i,f in enumerate(np.unique(st.f)):
        tr=rows[st.f!=f];te=rows[st.f==f]
        original=st.n[te,1:].copy();st.n[te,1:]=original[::-1]+37
        st.cache.clear()
        for model in st.models:
            cfg=result['selected'][i][model]; fresh=st.params(st.compute(tr,te),model,cfg,te)
            p=np.stack(np.broadcast_arrays(*fresh[:-1],int(fresh[-1]=='branch')),1)
            poison=max(poison,float(np.max(abs(p-pred['parameters_'+model][te]))));cases+=1
        st.n[te,1:]=original
    raw={}
    for label,mask in [('all',np.ones(len(y1),bool)),('start_one',st.n[:,0]==1)]:
        raw[label]={}
        for pers,use in [('mid_detected',y1>0),('mid_zero',y1==0)]:
            m=mask&use;raw[label][pers]=[int(m.sum()),int((m&(y2>0)).sum())]
    ck=0.
    for k in [.33,1.5,4]:
        yy=np.array([[0,0],[1,0],[0,2],[5,3],[2,9]])
        m1=np.full(len(yy),2.);m2=np.full(len(yy),3.);ret=3.
        calc=branching(yy,m1,m2,k,ret)
        for i,(n1,n2) in enumerate(yy):
            hh=np.arange(2000);kpost=k+n1;pm=(k+m1[i])/(k+m1[i]+ret*m1[i])
            cond=np.sum(nbinom.pmf(hh,kpost,pm)*poisson.pmf(n2,hh*m2[i]/(ret*m1[i])))
            ck=max(ck,abs(-np.log(cond)-calc[i,1]))
    info=dict(recovery_table=raw,same_model_blind_vs_observed_mid=updated,probability_max_absolute_log_error=maxerr,
              compound_offspring_max_log_error=ck,poisoned_open_parameter_sets=cases,max_change=poison,
              empirical_advantage_joint=avg(pred['scores_transport'][:,0]-s['empirical joint'][:,0]),
              joint_minus_empirical_by_block={str(g):float((pred['scores_transport'][:,0]-s['empirical joint'][:,0])[groups==g].mean()) for g in set(groups)} if st.external else None)
    Path(name+'-audit.json').write_text(json.dumps(info,indent=2));print(name,info,flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
