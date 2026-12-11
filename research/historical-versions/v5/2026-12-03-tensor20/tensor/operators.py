"""Small deterministic estimators for state by action interactions."""
import numpy as np


def ridge_coef(x, y, weights, penalty):
    """Weighted ridge through the origin, with a penalty in input units."""
    weights = weights / weights.sum()
    gram = (x.T * weights) @ x
    scale = np.maximum(np.diag(gram), 0.02)
    return np.linalg.solve(gram + np.diag(penalty * scale), (x.T * weights) @ y)


def cp_approx(coef, rank):
    """Greedy rank-one tensor approximation; not an optimal-rank certificate."""
    residual = coef.copy()
    result = np.zeros_like(coef)
    for _ in range(rank):
        v = np.linalg.svd(residual.reshape(residual.shape[0], -1), full_matrices=False)[0][:, 0]
        s = np.einsum("dao,d->ao",residual,v)
        w = np.linalg.svd(s,full_matrices=False)[0][:,0]
        for _ in range(12):
            u = np.einsum("dao,d,a->o",residual,v,w)
            u /= max(np.linalg.norm(u),1e-15)
            v = np.einsum("dao,a,o->d",residual,w,u)
            v /= max(np.linalg.norm(v),1e-15)
            w = np.einsum("dao,d,o->a",residual,v,u)
            w /= max(np.linalg.norm(w),1e-15)
        u = np.einsum("dao,d,a->o",residual,v,w)
        term = np.einsum("d,a,o->dao",v,w,u)
        result += term
        residual -= term
    return result


def tucker_approx(coef, rank):
    out = coef.copy()
    for axis in range(3):
        moved = np.moveaxis(coef,axis,0)
        basis = np.linalg.svd(moved.reshape(moved.shape[0],-1),full_matrices=False)[0][:,:rank]
        project = basis @ basis.T
        out = np.moveaxis(np.tensordot(project,np.moveaxis(out,axis,0),axes=(1,0)),0,axis)
    return out


def interaction(z,a):
    return (z[:,:,None]*a[:,None,:]).reshape(len(a),-1)


def action_features(a, poly):
    if not poly:
        return a
    i,j=np.triu_indices(a.shape[1],1)
    return np.column_stack((a,a[:,i]*a[:,j]))


def exp_median(values):
    x=np.median(values,axis=0)
    for _ in range(80):
        w=1/np.maximum(np.linalg.norm(values-x,axis=1),1e-8)
        y=(w/w.sum()) @ values
        if np.linalg.norm(y-x)<1e-9:
            break
        x=y
    return x
