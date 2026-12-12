"""Compile a uniform fourth-degree RNA approximation once per schedule, without a query."""
import sys
import time

import numpy as np
from scipy.optimize import linprog

from depth_bound import DATA,ROOT
from sources import write
from ustat_extension import _thin,prepare


def minimax(E,t):
    """Linear Chebyshev fit. Bound a possible residual in the dual equalities."""
    n,d=E.shape
    L=np.linalg.pinv(E)
    eta=np.linalg.norm(np.eye(d)-L@E,np.inf)
    if eta>=1:
        raise ValueError('no verified left inverse')
    ls=L@t
    residual=t-E@ls
    scale=np.max(abs(residual))
    if scale<1.e-13:
        return dict(b=ls,ordinary=ls,price=np.zeros(n),upper=scale,lower=0.,orth=0.,ls_bound=scale)
    # Remove the exactly representable direction before optimizing the small residual.
    rows=np.column_stack((np.r_[E,-E],-np.ones(2*n)))
    fit=linprog(np.r_[np.zeros(d),1.],A_ub=rows,b_ub=np.r_[residual,-residual]/scale,
                bounds=(None,None),method='highs-ds',
                options=dict(presolve=False,primal_feasibility_tolerance=1.e-10,
                             dual_feasibility_tolerance=1.e-10))
    if not fit.success:
        raise ValueError(fit.message)
    b=ls+fit.x[:-1]*scale
    price=fit.ineqlin.marginals[:n]-fit.ineqlin.marginals[n:]
    upper=float(np.max(abs(t-E@b)))
    # ||b*||_inf <= ||L||_inf (||t||_inf + upper)/(1-eta)
    size=np.linalg.norm(L,np.inf)*(np.linalg.norm(t,np.inf)+upper)/(1-eta)
    orth=np.linalg.norm(E.T@price,1)
    budget=np.linalg.norm(price,1)
    lower=max(0.,(abs(price@t)-size*orth)/budget)
    if upper+1e-11<lower or upper-lower>1.e-8:
        raise ArithmeticError((lower,upper))
    return dict(b=b,ordinary=ls,price=price,upper=upper,lower=lower,orth=orth,ls_bound=scale)


def check():
    E=_thin(10,4)
    rng=np.random.default_rng(5601)
    linear=minimax(E,E@rng.normal(size=35))
    assert linear['upper']<1.e-13
    t=rng.normal(size=286)
    example=minimax(E,t)
    v=example['price']
    laws=np.stack([v.clip(0),(-v).clip(0)])
    laws/=laws.sum(1,keepdims=True)
    np.testing.assert_allclose(np.diff(laws@E,axis=0),0.,atol=1.e-10)
    half=abs(np.diff(laws@t)[0])/2
    assert abs(half-example['upper'])<1e-8
    return dict(linear=linear['upper'],half_gap=half,nonlinear=example['upper'],lower=example['lower'])


def compile_all(name):
    # Do not read q4 here. Both model and observed projection are already frozen.
    with np.load(ROOT/(name+'_query.npz')) as f:
        logits,knots=f['rules'],f['knots']
    E=_thin(10,4)
    results={}
    for s in range(len(logits)):
        for j in range(len(knots)):
            plan=prepare(logits[s,j],knots[j])
            t=(E@plan.low+plan.high)@knots[j]
            line=minimax(E,t)
            line['truncated_bound']=np.max(abs(t-E@plan.low@knots[j]/plan.retained))
            for k,v in line.items():
                if k not in results:
                    results[k]=np.zeros((len(logits),len(knots))+np.shape(v))
                results[k][s,j]=v
    np.savez(ROOT/(name+'_compiled.npz'),**results)


def apply(name):
    with np.load(ROOT/(name+'_query.npz')) as f:
        q=f['q4']
    with np.load(ROOT/(name+'_compiled.npz')) as f:
        pred={k:np.einsum('nga,sga->sng',q,f[k]) for k in ('b','ordinary')}
        np.savez(ROOT/(name+'_compiled_prediction.npz'),**pred)


def report(name):
    d=np.load(ROOT/(name+'_compiled.npz'))
    a=np.load(ROOT/(name+'_compiled_prediction.npz'))
    b=np.load(ROOT/(name+'_interval.npz'))
    truth=np.load(ROOT/(name+'_oracle.npy'))
    assert np.all(abs(a['b']-truth)<=d['upper'][:,None]+1.e-10)
    assert np.all(b['width']<=2*d['upper'][:,None]+1.e-8)
    assert np.all(d['upper']<=d['ls_bound']+1.e-10)
    assert np.all(d['upper']<=d['truncated_bound']+1.e-10)
    def describe(x):
        return dict(mean=float(x.mean()),median=float(np.median(x)),max=float(x.max()))
    return dict(functions=d['upper'].size,approximation=describe(d['upper']),
          truncation=describe(d['truncated_bound']),least_squares=describe(d['ls_bound']),
          dual_gap=describe(abs(d['upper']-d['lower'])),orth=describe(d['orth']),
          realised=describe(abs(a['b']-truth)),realised_ls=describe(abs(a['ordinary']-truth)),
          realised_midpoint=describe(abs(b['midpoint']-truth)),queries=truth.size)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        write('evidence/depth_compiler_fixture.json',check())
        for source in DATA:
            start=time.monotonic()
            compile_all(source)
            print(source,'compile seconds',time.monotonic()-start,flush=True)
    elif sys.argv[1]=='apply':
        for source in DATA:
            apply(source)
    else:
        assert sys.argv[1]=='score'
        results={s:report(s) for s in DATA}
        write('evidence/depth_compiler.json',results)
        print(results)
