"""Finite-bag three-edge reference and four-moment outer bounds, one axis.

Only oracle() and evaluate() receive individual cell probabilities.
See analysis/depth-bound.md for the estimand and numerical certificates.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb

import numpy as np
from scipy.optimize import linprog


@lru_cache(None)
def _labels(r):
    # Lexicographic order of sorted tuples, identical to ustat_state._QUADS at r=4.
    return np.array([[x.count(k) for k in range(4)]
                     for x in combinations_with_replacement(range(4),r)],dtype=int)


@lru_cache(None)
def _thin(n,r):
    """Hypergeometric thinning from n labels to r, one row per n-count vector."""
    choose = np.array([[comb(i,j) for j in range(r+1)] for i in range(n+1)])
    factors = choose[_labels(n)[:,None,:],_labels(r)[None,:,:]]
    return factors.prod(-1)/comb(n,r)


@lru_cache(None)
def _join(a,b):
    table = {tuple(x):i for i,x in enumerate(_labels(a+b))}
    row = np.array([table[tuple(x+y)] for x in _labels(a) for y in _labels(b)])
    weight = _thin(a+b,a)[row,np.repeat(np.arange(len(_labels(a))),len(_labels(b)))]
    return row,weight


def _terms(rules,pair):
    # Row mass at degree r is the probability that a random tree needs r leaves.
    terms = {1:np.eye(4)}
    for unary,binary in rules:
        result = {i:(1.-pair)*(u@unary) for i,u in terms.items()}
        for a,b in combinations_with_replacement(sorted(terms),2):
            row,weight = _join(a,b)
            merged = np.einsum('ai,bj,ijk->abk',terms[a],terms[b],binary).reshape(-1,4)
            merged *= (pair*(1 if a==b else 2)*weight)[:,None]
            if a+b not in result:
                result[a+b] = np.zeros((len(_labels(a+b)),4))
            np.add.at(result[a+b],row,merged)
        terms = result
    return terms


@dataclass(frozen=True)
class Plan:
    n: int
    pair: float
    rules: tuple
    knots: np.ndarray
    low: np.ndarray
    high: np.ndarray
    retained: float
    omitted: float


def prepare(logits,knots,n=10,pair=.25):
    """Compile three exogenous [10,4] logit tables and four RNA knots, no query."""
    logits = np.asarray(logits,dtype=float)
    knots = np.asarray(knots,dtype=float)
    if logits.shape!=(3,10,4) or knots.shape!=(4,) or not 0.<=pair<=1.:
        raise ValueError('expected [3,10,4] logits, four knots and a binary probability')
    if not np.isfinite(logits).all() or not np.isfinite(knots).all():
        raise ValueError('finite rules and knots required')
    if n not in (8,9,10):
        raise ValueError('this finite three-edge check supports bags of 8, 9 or 10 cells')
    rows = np.exp(logits-logits.max(-1,keepdims=True))
    rows /= rows.sum(-1,keepdims=True)
    i,j = np.triu_indices(4)
    table = np.empty((3,4,4,4))
    table[:,i,j] = table[:,j,i] = rows
    rules = tuple((a[[0,4,7,9]],b) for a,b in zip(rows,table))
    parts = _terms(rules,pair)
    low = sum(_thin(4,r)@parts[r] for r in range(1,5))
    high = sum(_thin(n,r)@parts[r] for r in range(5,9))
    w,h = float(low[0].sum()),float(high[0].sum())
    if max(abs(w+h-1),abs(low.sum(1)-w).max(),abs(high.sum(1)-h).max())>1.e-11:
        raise ArithmeticError('inconsistent tree probabilities')
    return Plan(int(n),float(pair),rules,knots.copy(),low,high,w,h)


def _plugin(q,plan):
    v = (q@_labels(4))/4.
    for a,b in plan.rules:
        v = (1.-plan.pair)*(v@a)+plan.pair*np.einsum('i,j,ijk->k',v,v,b)
    return float(v@plan.knots)


def oracle(p,plan):
    """Full finite response via independent categorical assignments to each cell."""
    p = np.asarray(p,dtype=float)
    if (p.shape!=(plan.n,4) or (p<0.).any() or
            not np.allclose(p.sum(1),1.,atol=1.e-11,rtol=0.)):
        raise ValueError('expected normalized float64 per-cell probabilities [n,4]')
    z = np.ones(1)
    for i,v in enumerate(p):
        row,_ = _join(i,1)
        z = np.bincount(row,weights=(z[:,None]*v).ravel(),minlength=len(_labels(i+1)))
    z /= z.sum()
    q = np.einsum('b,ba->a',z,_thin(plan.n,4))
    full = q@plan.low+z@plan.high
    return dict(q4=q.tolist(),exact=float(full@plan.knots),exact_probabilities=full.tolist())


def _dot(rows,v):
    return np.einsum('ba,a->b',rows,v)


def _solve(c,q,e,active,present,inverse,witness):
    # Minimize c.z with e.T @ z = q. Bins absent from q eliminate entire n-count rows.
    cost = c[active]
    if inverse is None:
        eq = e[active][:,present].T
        result = linprog(cost,A_eq=eq,b_eq=q[present],method='highs-ds',
                         # Preserve positive bins below the presolve threshold.
                         options=dict(presolve=False,primal_feasibility_tolerance=1.e-10,
                                      dual_feasibility_tolerance=1.e-10))
        if not result.success:
            raise ValueError('infeasible or numerically unresolved q4: '+result.message)
        z = result.x
        prices = result.eqlin.marginals
    else:
        z = inverse@q[present]
        prices = inverse.T@cost
    if z.min() < -1.e-8:
        raise ValueError('negative extension weights')
    z = z.clip(min=0.)
    residual = float(abs(np.einsum('b,ba->a',z,e[active])-q).max())
    if residual>2.e-8 or abs(z.sum()-1.)>2.e-8:
        raise ValueError('q4 must be a feasible double-precision count distribution')

    # Recover a global dual including excluded rows. A constant shift is feasible
    # because each row of e sums to one. Add a scale-aware floating point guard.
    dual = np.zeros(len(q))
    dual[present] = prices
    if not active.all():
        missing = e[~active][:,~present].sum(1)
        residual_cost = c[~active]-_dot(e[~active],dual)
        dual[~present] = min(0.,float((residual_cost/missing).min()))
    guard = 256*np.finfo(float).eps*(1+abs(dual).max()+abs(c).max())
    dual -= max(0.,float((_dot(e,dual)-c).max()))+guard
    violation = float((_dot(e,dual)-c).max())
    if violation>0.:
        raise ArithmeticError('dual feasibility repair failed')
    lower = float(q@dual-guard)
    primal = float(z@cost)
    info = dict(residual=residual,gap=abs(primal-lower),dual_violation=max(0.,violation))
    if witness:
        info.update(dual=dual.tolist(),dual_bound=lower,guard=float(guard),objective=primal,
                    index=np.flatnonzero(active)[z>0.].tolist(),weight=z[z>0.].tolist())
    return lower,info


def interval(q4,plan,witness=False):
    """Outer RNA interval using only a normalized vector of 35 unordered bins.

    Compile the plan without access to cell probabilities. Input bins need the
    multinomial multiplicity, exactly as in ustat_model.query before float32.
    """
    q = np.asarray(q4,dtype=float)
    if (q.shape!=(35,) or not np.isfinite(q).all() or (q<0.).any() or
            abs(q.sum()-1.)>1.e-10):
        raise ValueError('35 normalized nonnegative float64 bins required')
    q = q/q.sum()
    e = _thin(plan.n,4)
    present = q>0.
    active = ~(e[:,~present]>0.).any(1)
    if not active.any():
        raise ValueError('no count vector compatible with the observed bins')
    inverse = None
    if active.sum()<=present.sum():
        eq = e[active][:,present].T
        if np.linalg.matrix_rank(eq)==active.sum():
            inverse = np.linalg.pinv(eq)
    h,w = plan.omitted,plan.retained
    low = float(q@plan.low@plan.knots)
    cost = plan.high@plan.knots/h if h>0. else np.zeros(len(e))
    lo,a = _solve(cost,q,e,active,present,inverse,witness)
    hi,b = _solve(-cost,q,e,active,present,inverse,witness)
    lower = low+h*max(float(cost[active].min()),lo)
    upper = low+h*min(float(cost[active].max()),-hi)
    if lower>upper:
        raise ArithmeticError('inconsistent lower and upper certificates')
    trunc = low/w if w else None
    result = dict(lower=lower,upper=upper,midpoint=(lower+upper)/2.,width=upper-lower,
                  truncated=trunc,plugin=_plugin(q,plan),retained_mass=w,omitted_mass=h,
                  active_counts=int(active.sum()),unique_solution=inverse is not None,
                  mass_bound=h*float(np.ptp(plan.knots)),
                  truncation_bound=None if trunc is None else max(abs(trunc-lower),abs(trunc-upper)),
                  primal_residual=max(a['residual'],b['residual']),
                  dual_gap=h*max(a['gap'],b['gap']),
                  dual_violation=max(a['dual_violation'],b['dual_violation']))
    if witness:
        result.update(lower_witness=a,upper_witness=b)
    return result


def evaluate(p,logits,knots,pair=.25,witness=False):
    """Evaluation harness. Only the scoring side receives per-cell probabilities."""
    plan = prepare(logits,knots,len(p),pair)
    truth = oracle(p,plan)
    report = interval(truth['q4'],plan,witness)
    if not report['lower']-1.e-9<=truth['exact']<=report['upper']+1.e-9:
        raise ArithmeticError('extension missed the finite-bag oracle')
    return dict(**report,**truth)


def _subset_reference(p,plan):
    # Independently recurse on subsets of actual cell indices, not count vectors.
    from itertools import combinations
    n = len(p)
    prev = {1:{(i,):p[i] for i in range(n)}}
    for a,b in plan.rules:
        new = {}
        for r in range(1,2*max(prev)+1):
            new[r] = {}
            for ids in combinations(range(n),r):
                v = np.zeros(4)
                if r in prev:
                    v += (1.-plan.pair)*(prev[r][ids]@a)
                for i in prev:
                    j = r-i
                    if j not in prev:
                        continue
                    left = list(combinations(ids,i))
                    right = [tuple(k for k in ids if k not in s) for s in left]
                    x = np.array([prev[i][s] for s in left])
                    y = np.array([prev[j][s] for s in right])
                    v += plan.pair*np.einsum('ai,aj,ijk->k',x,y,b)/len(x)
                new[r][ids] = v
        prev = new
    parts = np.array([np.mean(list(prev[r].values()),axis=0) for r in range(1,9)])
    return parts.sum(0),parts[:4].sum(0)


def check():
    """Verify subset recursion, the primal and dual witnesses and a real ambiguity."""
    import json
    rng = np.random.default_rng(1937)
    rules = rng.normal(size=(3,10,4))
    knots = np.array([0.,.8,2.1,6.])
    hard = np.eye(4)[[0,0,0,0,1,2,3,3,2,0]]
    sparse = hard.copy()
    sparse[3:] = np.eye(4)[0]
    sparse[:3] = rng.dirichlet(np.ones(4),size=3)
    dense = rng.dirichlet(np.ones(4),size=10)
    results = {}
    for name,p,pair in [('hard',hard,.25),('sparse',sparse,.25),('dense',dense,.25),
                        ('unary',dense[:8],0.),('binary',dense[:9],1.)]:
        plan = prepare(rules,knots,len(p),pair)
        truth = oracle(p,plan)
        q = np.array(truth['q4'])
        data = interval(q,plan,witness=True)
        json.dumps(data,allow_nan=False)
        full,low = _subset_reference(p,plan)
        np.testing.assert_allclose(full,truth['exact_probabilities'],atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(low,q@plan.low,atol=1.e-12,rtol=0.)
        affine = p.mean(0)
        for a,b in plan.rules:
            table = (1.-pair)*(a[None]+a[:,None])/2+pair*b
            affine = np.einsum('i,j,ijk->k',affine,affine,table)
        np.testing.assert_allclose(affine@knots,data['plugin'],atol=1.e-12,rtol=0.)
        assert data['lower']-1.e-10<=truth['exact']<=data['upper']+1.e-10
        assert data['primal_residual']<2.e-8 and data['dual_gap']<1.e-7
        if name in ('hard','sparse','unary'):
            assert data['width']<1.e-9
        if pair==1.:
            assert data['truncated'] is None
        else:
            assert data['truncation_bound']<=data['mass_bound']+1.e-10
        e = _thin(len(p),4)
        cost = plan.high@knots/plan.omitted if plan.omitted else np.zeros(len(e))
        for sign,key in ((1,'lower_witness'),(-1,'upper_witness')):
            proof = data[key]
            z = np.zeros(len(e))
            z[proof['index']] = proof['weight']
            np.testing.assert_allclose(z@e,q,atol=2.e-8,rtol=0.)
            assert np.max(e@proof['dual']-sign*cost)<=1.e-11
            assert q@proof['dual']<=sign*z@cost+1.e-7
        results[name] = dict(error=float(abs(full@knots-truth['exact'])),
                             width=data['width'],dual_gap=data['dual_gap'])
    # Equal first four power sums from two phases of a regular pentagon.
    binary = np.full((3,10,4),-9.)
    binary[:,:,0] = 9.
    binary[:,4,0],binary[:,4,1] = -9.,9.
    def ambiguous(phase):
        x = np.r_[.5+.49*np.cos(2*np.pi*np.arange(5)/5+phase),np.full(5,.8)]
        p = np.zeros((10,4))
        p[:,0],p[:,1] = 1.-x,x
        return evaluate(p,binary,np.arange(4.))
    a,b = ambiguous(0.),ambiguous(np.pi/5)
    np.testing.assert_allclose(a['q4'],b['q4'],atol=1.e-12,rtol=0.)
    assert a['lower']-1.e-10<=b['exact']<=a['upper']+1.e-10
    gap = abs(a['exact']-b['exact'])
    assert gap>1.e-9
    results['ambiguity'] = dict(gap=gap,width=a['width'])
    return results
