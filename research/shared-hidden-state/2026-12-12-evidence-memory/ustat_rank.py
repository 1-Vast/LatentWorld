"""One action and clock, training sources only. See analysis/rank-test.md.

Only fixed, externally encoded iid cells and independent group clusters justify
the conditional 95% interpretation. No file I/O, outcome labels or model fits.
"""
import math

import numpy as np
import torch


_TOL = 1.e-12  # eigenvalues of normalized Gram matrices, squared singular values
_C = 1.9
_I, _J = np.triu_indices(4)
_M = np.where(_I==_J,1.,2.)


def _grouping(identity,n):
    if isinstance(identity,torch.Tensor):
        identity = identity.detach().cpu().tolist()
    if len(identity)!=n or n==0:
        raise ValueError('one stable group ID per source in a nonempty block is required')
    labels = {}
    codes = []
    for group in identity:
        if group is None or (isinstance(group,(float,np.floating)) and not np.isfinite(group)):
            raise ValueError('missing identity')
        codes.append(labels.setdefault(group,len(labels)))
    count = np.bincount(codes)
    start = np.cumsum(count)-count
    order = np.argsort(codes)
    weights = 1./(len(count)*count[codes])
    return weights,order,start,count


def _group_stats(state,grouping):
    """One axis. Average across cultures within each ID before deleting any ID."""
    weights,order,start,count = grouping
    x,u2,u3,u4 = state
    for current,previous in zip(state,(np.ones(len(x)),x,u2,u3)):
        if (current<0.).any() or not np.allclose(current.sum(-1),previous,atol=1.e-8,rtol=0.):
            raise ValueError('expected nonnegative, normalized marginally consistent starting moments')
        for i in range(1,current.ndim-1):
            if not np.allclose(current,current.swapaxes(i,i+1),atol=1.e-8,rtol=0.):
                raise ValueError('starting moments must be symmetric')
    q = u2[:,_I,_J]*_M
    h = u4[:,_I[:,None],_J[:,None],_I,_J]*_M[:,None]*_M
    def group_mean(rows):
        return np.add.reduceat(rows[order],start,axis=0)/count[:,None,None]
    empirical = group_mean(q[:,:,None]*q[:,None,:])
    corrected = group_mean((h+h.transpose(0,2,1))/2.)
    # Remove the whole affine span, including the intercept carried by sum(x).
    w = np.sqrt(weights[:,None])
    left,s,_ = np.linalg.svd(w*x,full_matrices=False)
    basis = left[:,s*s>_TOL]
    v = w*q[:,_I!=_J]
    residual = v-basis@(basis.T@v)
    rs = np.linalg.svd(residual,compute_uv=False)
    return empirical,corrected,basis.shape[1],rs


def _axis(state,grouping,threshold):
    empirical,corrected,xrank,rs = _group_stats(state,grouping)
    m = len(corrected)
    p,h = empirical.mean(0),corrected.mean(0)
    ps,hs = np.linalg.eigvalsh(p),np.linalg.eigvalsh(h)
    noise = float(np.max(abs(np.linalg.eigvalsh(p-h))))
    # Nonnegative joint probability matrices have eigenvalues >= -1/2.
    w,v = np.linalg.eigh(corrected)
    logsum = np.einsum('gik,gk,gjk->ij',v,np.log1p(_C*w),v,optimize=True)
    spectrum = np.linalg.eigvalsh(logsum)
    lower = min(len(state[0]),int((spectrum>threshold+_TOL).sum()))
    row = dict(x_rank=xrank,residual_rank=int((rs*rs>_TOL).sum()),
               empirical_rank=int((ps>_TOL).sum()),corrected_positive=int((hs>_TOL).sum()),
               corrected_negative=int((hs < -_TOL).sum()),corrected_min=float(hs[0]),
               correction_norm=noise,conditional_rank95=lower,conditional_curvature95=max(0,lower-4),
               residual_singular=rs.tolist(),empirical_eigen=ps.tolist(),
               corrected_eigen=hs.tolist(),log_eigen=spectrum.tolist(),
               drop_empirical_min=None,drop_corrected_min=None,drop_max_norm=None,
               stable_curvature=None)
    if m>1:
        dp = (m*p-empirical)/(m-1)
        dh = (m*h-corrected)/(m-1)
        drop_norm = float(np.max(abs(np.linalg.eigvalsh(dh-h))))
        # One common positive subspace for both estimates and all group deletions.
        radius = max(noise,drop_norm,float(np.max(abs(np.linalg.eigvalsh(dp-h)))))
        row.update(drop_empirical_min=int((np.linalg.eigvalsh(dp)>_TOL).sum(1).min()),
                   drop_corrected_min=int((np.linalg.eigvalsh(dh)>_TOL).sum(1).min()),
                   drop_max_norm=drop_norm,stable_curvature=max(0,int((hs>radius+_TOL).sum())-4))
    return row


def rank_audit(state,identity):
    """Return strict JSON data for one block of State tensors [N,D,4,...,4].

    Repeated cultures within the same ID share a total weight of 1/groups.
    The caller must remove duplicate windows of the same source bag.
    """
    n,d = state.u1.shape[:2]
    if not d or len(state)!=4:
        raise ValueError('expected at least one axis with four moments')
    for r,u in enumerate(state,1):
        if u.dtype!=torch.float64 or u.shape!=(n,d)+(4,)*r:
            raise ValueError('expected float64 [N,D,4,...,4] initial tensors')
    grouping = _grouping(identity,n)
    count = grouping[-1]
    threshold = math.log(10*d/.05)
    moments = [u.detach().cpu().numpy() for u in state]
    axes = []
    for j in range(d):
        row = _axis([u[:,j] for u in moments],grouping,threshold)
        axes.append(dict(axis=j,**row))
    return dict(n=n,groups=len(count),axes=d,largest_group=int(count.max()),
                gram_tol=_TOL,log_scale=_C,log_threshold=threshold,
                min_groups_for_any95=math.floor(5*threshold/_C)+1,
                min_groups_for_full95=math.floor(10*threshold/_C)+1,by_axis=axes)


def summary(report):
    """Compact counts and coordinate ranges. No individual IDs or per-axis arrays."""
    result = {k:v for k,v in report.items() if k!='by_axis'}
    rows = report['by_axis']
    def span(key):
        values = [r[key] for r in rows if r[key] is not None]
        if not values:
            return None
        return dict(min=min(values),median=float(np.median(values)),max=max(values))
    for key in ('x_rank','residual_rank','empirical_rank','corrected_positive',
                'corrected_negative','corrected_min','correction_norm','drop_empirical_min',
                'drop_corrected_min','drop_max_norm','stable_curvature','conditional_rank95',
                'conditional_curvature95'):
        result[key] = span(key)
    result.update(full_design_axes=sum(r['x_rank']==4 and r['residual_rank']==6 for r in rows),
                  negative_axes=sum(r['corrected_negative']>0 for r in rows),
                  deletion_fragile_axes=(sum(r['drop_empirical_min']<r['empirical_rank']
                                              for r in rows) if result['groups']>1 else None),
                  supported_axes95=sum(r['conditional_curvature95']>0 for r in rows),
                  all_six_axes95=sum(r['conditional_curvature95']==6 for r in rows))
    return result


def check():
    """Deterministic fixtures, including exact enumeration under one shared population."""
    import json
    from itertools import product
    from ustat_state import State,initial

    def audit(bags,ids):
        raw = initial(bags)
        report = rank_audit(State(*(u[:,None] for u in raw)),ids)
        json.dumps([report,summary(report)],allow_nan=False)
        return report['by_axis'][0]

    # Each homogeneous bag supplies its exact population moments. Vertices and
    # edge midpoints distinguish all ten degree-two Bernstein coefficients.
    eye = torch.eye(4,dtype=torch.float64)
    points = torch.stack([(eye[i]+eye[j])/2 for i,j in zip(_I,_J)])
    bags = points[:,None].expand(-1,4,-1)
    full = audit(bags,range(10))
    assert full['x_rank']==4 and full['residual_rank']==6
    assert full['drop_empirical_min']==9 and full['drop_corrected_min']==9
    assert full['correction_norm']<1.e-12 and full['conditional_curvature95']==0
    ix = [7,3,9,1,0,1,4,2,5,8,1,6]
    perm = audit(bags[ix][:,:,[2,0,3,1]],['group'+str(i) for i in ix])
    for key in ('residual_singular','empirical_eigen','corrected_eigen','log_eigen'):
        np.testing.assert_allclose(full[key],perm[key],atol=1.e-11,rtol=0.)
    # All 4**4 equiprobable bags from a single uniform latent composition.
    draws = torch.tensor(list(product(range(4),repeat=4)))
    pseudo = audit(eye[draws],range(len(draws)))
    assert pseudo['residual_rank']==6 and pseudo['empirical_rank']==10
    assert pseudo['corrected_positive']==1 and pseudo['corrected_negative']==0
    assert pseudo['conditional_curvature95']==0
    indefinite = audit(eye[torch.tensor([[0,0,0,1]])],['one'])
    assert abs(indefinite['corrected_min']+.5)<1.e-12
    assert indefinite['drop_max_norm'] is None and indefinite['residual_rank']==0
    # A high-support synthetic design with deterministic, independent groups.
    dense = audit(bags.repeat(100,1,1),range(1000))
    assert dense['conditional_curvature95']==6 and dense['stable_curvature']==6
    return dict(full_residual=full['residual_rank'],delete_min=full['drop_empirical_min'],
                pseudo_empirical=pseudo['empirical_rank'],pseudo_corrected=pseudo['corrected_positive'],
                single_min=indefinite['corrected_min'],dense_supported=dense['conditional_curvature95'],
                group_permutation=True)
