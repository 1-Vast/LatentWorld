"""Can any strength of the frozen rank dependence beat the direct comparator? Test-only diagnostic."""
import json
from pathlib import Path
import numpy as np
from flow import tilt,weights


def main():
    report=json.loads(Path('flow-results.json').read_text())
    out={}
    for name,s in report.items():
        with np.load(name+'-pred.npz') as p:
            j=p['flow_joint']
            m,f=j.sum(2),j.sum(1)
            def direction(p):
                return np.stack([.99*tilt((row-.01/8)/.99) for row in p])
            outer=m[:,:,None]*f[:,None,:]
            axis=direction(m)[:,:,None]*direction(f)[:,None,:]
            emp=p['truth'][:,1,:,None]*p['truth'][:,2,None,:]
            w=weights(p['groups'])
        with np.load(f"{name}-{s['alphas']['flow']}-fit.npz") as ck:
            k=float(ck['weights']@(ck['modes'][:,0]*ck['modes'][:,1]))
        def loss(k):
            t=outer+k*axis
            return -w@((emp*np.log(t/m[:,:,None])).sum((1,2)))
        def deriv(k):
            return -w@((emp*axis/(outer+k*axis)).sum((1,2)))
        # Convex one-dimensional NLL; full feasible interval for this bounded family.
        a,b=-.81,.81
        if deriv(a)>=0: best=a
        elif deriv(b)<=0: best=b
        else:
            for _ in range(64):
                mid=(a+b)/2
                if deriv(mid)<0:a=mid
                else:b=mid
            best=(a+b)/2
        err=float(np.max(abs(j-outer-k*axis)))
        assert err<1e-12 and abs(loss(k)-s['metrics']['flow']['future_given_mid'])<1e-10
        out[name]=dict(trained_covariance=k,max_direct_table_difference=err,
            oracle_covariance=float(best),oracle_NLL=float(loss(best)),zero_covariance_NLL=float(loss(0)),
            same_info_direct_NLL=s['metrics']['direct']['future_given_mid'],
            diagnostic='oracle uses this cohort test labels; all base marginals and directions frozen')
    Path('collapse.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
