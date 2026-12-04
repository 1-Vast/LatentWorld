"""Property checks for ray identifiability, weighted coordinates and downstream ambiguity."""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space


def test(seed):
    rng=np.random.default_rng(seed)
    a=rng.normal(size=(5,8)); b=rng.normal(size=(3,8))
    z=rng.normal(size=8);q=a@z;q/=np.linalg.norm(q)
    c=a-np.outer(q,q@a)
    n=null_space(c,rcond=1e-10)
    assert n.shape==(8,4)
    # In a declared ellipsoid the maximizing response difference is sharp.
    s=rng.normal(size=(8,8));g=s.T@s+np.eye(8)
    l=np.linalg.cholesky(np.linalg.inv(g))
    def solve(a,b,l):
        v=null_space((a-np.outer(q,q@a))@l,rcond=1e-10)
        _,scale,vt=np.linalg.svd(b@l@v,full_matrices=False)
        move=l@v@vt[0]
        return scale[0],move
    value,move=solve(a,b,l)
    sharp=abs(np.linalg.norm(b@move)-value)
    gauge=rng.normal(size=(8,8))+3*np.eye(8)
    inv=np.linalg.inv(gauge)
    gnew=inv.T@g@inv
    # Transport the square root, bypassing an unnecessary inverse of an ill-conditioned metric.
    vnew,_=solve(a@inv,b@inv,gauge@l)
    reinverted,_=solve(a@inv,b@inv,np.linalg.cholesky(np.linalg.inv(gnew)))
    # Sign is preserved in the interior for a small perturbation but need not be
    # preserved at the entire trust radius; the norm result is for the tangent.
    eps=.25*np.linalg.norm(a@z)/(np.linalg.norm(a@move)+1e-12)
    cross=np.linalg.norm((a@(z+eps*move))/np.linalg.norm(a@(z+eps*move))-q)
    p=np.linalg.pinv(a)@q;h=a.T@rng.normal(size=5)
    hkernel=null_space(a)[:,0]
    shift=hkernel*(2*abs(hkernel@p)+1)
    assert (hkernel@(p+shift))*(hkernel@(p-shift))<0
    null_prediction=abs(h@shift)
    # A consistent fixed direction and elapsed time leave speed along the path free.
    grid=np.linspace(0,1,10001)
    times=[]
    for k in (0.,.8,-.8):
        speed=1/(1+k*(2*grid-1))
        times.append(float(np.trapz(1/speed,grid)))
    assert np.allclose(times,1.)
    return sharp,abs(vnew-value),cross,null_prediction,abs(move@g@move-1),abs(reinverted-value)


if __name__=="__main__":
    out=Path(__file__).with_name("identification.json")
    v=np.max([test(i) for i in range(100)],axis=0)
    assert max(v[:5])<1e-7
    out.write_text(json.dumps(dict(seeds=100,max_error=dict(zip(
        ("sharp_bound","metric_reparameterization","same_direction","rowspace_invariance","unit_metric","explicit_double_inversion"),v.tolist()))),indent=2))
