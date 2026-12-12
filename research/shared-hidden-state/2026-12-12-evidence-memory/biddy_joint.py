"""Fixed matched-marginal pair heads for the Biddy lineage evaluation."""
import json
from pathlib import Path

import numpy as np


def _counts(counts, minimum):
    c = np.asarray(counts,dtype=np.float64)
    if (c.ndim!=2 or c.shape[1]!=3 or not np.isfinite(c).all() or
            (c<0).any() or np.any(c!=np.floor(c))):
        raise ValueError('counts must be nonnegative integer-valued [ancestor, 3] arrays')
    n = c.sum(1)
    if not np.isfinite(n).all() or (n<minimum).any():
        raise ValueError(f'each ancestor must have at least {minimum} descendants')
    return c,n


def truth(counts):
    """Ordered categories from two distinct observed descendants."""
    c,n = _counts(counts,2)
    left = c/n[:,None]
    denominator = n[:,None]-1
    table = left[:,:,None]*(c/denominator)[:,None,:]
    k = np.arange(3)
    table[:,k,k] = left*(np.maximum(c-1,0)/denominator)
    return table


def wrong(counts,component):
    """Pair with a uniformly selected ancestor outside the query component."""
    c,n = _counts(counts,2)
    component = np.asarray(component)
    if (component.shape!=n.shape or component.dtype.kind not in 'buiUfS' or
            (component.dtype.kind=='f' and not np.isfinite(component).all())):
        raise ValueError('expected one valid component key per ancestor')
    p = c/n[:,None]
    q = np.full_like(p,np.nan)
    for key in np.unique(component):
        own = component==key
        if (~own).any():
            q[own] = p[~own].mean(0)
    table = p[:,:,None]*q[:,None,:]
    return .5*(table+table.transpose(0,2,1))


def _match(p,kernel):
    """Symmetric IPF in log space, with a final floating-point margin repair."""
    if len(p)==0:
        return np.empty((0,3,3),dtype=np.float64)
    target, logk = np.log(p),np.log(kernel)
    scale = target.copy()
    for _ in range(4096):
        logq = logk+(scale[:,:,None]+scale[:,None,:])
        error = target-np.logaddexp.reduce(logq,axis=2)
        if np.max(np.abs(error))<=3.e-13:
            break
        scale += .5*error
    else:
        raise RuntimeError('symmetric IPF did not converge')
    table = np.exp(logq)
    contraction = np.minimum(1.,p/np.maximum(table.sum(2),np.nextafter(0.,1.)))
    table *= np.minimum(contraction[:,:,None],contraction[:,None,:])
    k = np.arange(3)
    table[:,k,k] += np.maximum(p-table.sum(2),0.)
    return table


def heads(p,train_counts):
    """Fit train-only dependence and apply it to each strictly positive marginal."""
    p = np.asarray(p,dtype=np.float64)
    if (p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or (p<=0).any() or
            not np.allclose(p.sum(1),1.,rtol=0.,atol=1.e-12)):
        raise ValueError('p must be normalized positive probabilities [ancestor, 3]')
    train,n = _counts(train_counts,0)
    train = train[n>=2]
    independent = p[:,:,None]*p[:,None,:]
    if len(train):
        empirical = truth(train).mean(0)
        m = empirical.sum(1)
        same = m@m
        rho = np.clip((np.trace(empirical)-same)/(1-same),0.,.9) if same<1. else 0.
        ipf = _match(p,.95*empirical+.05/9.)
    else:
        rho,ipf = 0.,independent.copy()
    uniform = (1-rho)*independent
    k = np.arange(3)
    uniform[:,k,k] += rho*p
    return dict(independent=independent,uniform=uniform,ipf=ipf,mixture=.5*(uniform+ipf))


def check():
    """Compare distinct-cell and wrong-component enumeration and extreme margins."""
    c = np.array([[2,1,0],[0,0,3],[1,1,2],[2,0,1]])
    component = np.array([0,0,1,2])
    cells = [np.repeat(np.arange(3),v) for v in c]
    actual, distractor = truth(c),wrong(c,component)
    expected, swapped = np.zeros_like(actual),np.zeros_like(actual)
    for i,x in enumerate(cells):
        for j,a in enumerate(x):
            for k,b in enumerate(x):
                if j!=k:
                    expected[i,a,b] += 1/(len(x)*(len(x)-1))
        peers = np.flatnonzero(component!=component[i])
        for j in peers:
            for a in x:
                for b in cells[j]:
                    term = .5/(len(peers)*len(x)*len(cells[j]))
                    swapped[i,a,b] += term
                    swapped[i,b,a] += term
    np.testing.assert_allclose(actual,expected,atol=2.e-15,rtol=0.)
    np.testing.assert_allclose(distractor,swapped,atol=2.e-15,rtol=0.)
    assert np.isnan(wrong(c,np.zeros(len(c)))).all()
    for table in (actual,distractor):
        np.testing.assert_allclose(table.sum((1,2)),1.,atol=2.e-15,rtol=0.)
        np.testing.assert_allclose(table,table.transpose(0,2,1),atol=2.e-15,rtol=0.)

    tiny = np.nextafter(0.,1.)
    p = np.array([[.2,.3,.5],[1.,2*tiny,tiny],[1.e-230,.49,.51],[.499,.5,.001]])
    train = np.vstack((c,[[0,0,0],[0,1,0]]))
    tests = {'mixed':heads(p,train),'concentrated':heads(p,[[10,0,0],[40,0,0]]),
             'no_pair':heads(p,[[0,0,0],[0,0,1]])}
    orders = [2,0,1]
    reordered = heads(p[:,orders],train[:,orders])
    clipped = heads(p,[[3,0,0],[0,4,0],[0,0,5]])
    diagonal = p[:,:,None]*np.eye(3)
    np.testing.assert_allclose(clipped['uniform'],.1*clipped['independent']+.9*diagonal,
                               atol=2.e-15,rtol=0.)
    errors = {}
    for group,models in tests.items():
        errors[group] = {}
        for name,table in models.items():
            assert np.isfinite(table).all() and (table>=0).all()
            np.testing.assert_array_equal(table,table.transpose(0,2,1))
            np.testing.assert_allclose(table.sum((1,2)),1.,atol=2.e-15,rtol=0.)
            np.testing.assert_allclose(table.sum(2),p,atol=2*tiny,rtol=2.e-12)
            if group=='mixed':
                np.testing.assert_allclose(reordered[name],table[:,orders][:,:,orders],atol=2.e-14,rtol=0.)
            if group=='no_pair':
                np.testing.assert_array_equal(table,models['independent'])
            errors[group][name] = float(np.max(np.abs(table.sum(2)-p)))
    for name,model in heads(p,c).items():
        np.testing.assert_array_equal(model,tests['mixed'][name])
    return dict(max_marginal_errors=errors,truth_enumeration=float(np.max(abs(actual-expected))),
                wrong_enumeration=float(np.max(abs(distractor-swapped))),single_component='all_nan')


if __name__=='__main__':
    Path('evidence/biddy_joint_check.json').write_text(
        json.dumps(check(),indent=2,allow_nan=False)+'\n',encoding='utf-8')
