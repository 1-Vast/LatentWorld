"""Numerically verify the sign-cone metric under nonorthogonal latent coordinates."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize


def project(A,G,h,sign,weights):
    norms=np.sqrt(np.sum(A*np.linalg.solve(G,A.T).T,axis=1))
    a=sign[:,None]*A/norms[:,None]
    def fun(u):
        d=u-h; conflict=np.minimum(a@u,0)
        return .5*d@G@d + .5*weights@(conflict**2), G@d+a.T@(weights*conflict)
    u=minimize(fun,h,jac=True,method="BFGS",options={"gtol":1e-11}).x
    active=(a@u)<0
    return np.linalg.solve(G+a[active].T@(weights[active,None]*a[active]),G@h)


def run():
    rng=np.random.default_rng(319)
    delta=[];ie=[];kernel=[];zero=[]
    for _ in range(40):
        b=rng.normal(size=(9,5));g=b.T@b+.2*np.eye(5)
        j=rng.normal(size=(3,5));h=rng.normal(size=5);sign=rng.choice([-1,1],3);w=rng.uniform(.2,2,3)
        s=np.linalg.svd(rng.normal(size=(5,5)),full_matrices=False)
        mat=(s[0]*np.linspace(.4,2.4,5))@s[2];inv=np.linalg.inv(mat)
        u=project(j,g,h,sign,w);v=project(j@inv,inv.T@g@inv,mat@h,sign,w)
        delta.append(np.linalg.norm(inv@v-u))
        ue=project(j,np.eye(5),h,sign,w)
        ie.append(np.linalg.norm(inv@project(j@inv,np.eye(5),mat@h,sign,w)-ue))
        normal=g@(u-h)
        kernel.append(np.linalg.norm(normal-j.T@np.linalg.lstsq(j.T,normal,rcond=None)[0]))
        # If h=0 and constraints are homogeneous, every term is nonnegative and 0 is unique.
        zero.append(np.linalg.norm(project(j,g,h*0,sign,w)))
    return dict(cases=40,pullback_equivariance_max=max(delta),naive_euclidean_mean=float(np.mean(ie)),
                kernel_orthogonality_max=max(kernel),zero_input_max=max(zero))


if __name__=="__main__":
    d=run()
    assert d["pullback_equivariance_max"]<1e-8 and d["kernel_orthogonality_max"]<1e-8
    Path(sys.argv[1]).write_text(json.dumps(d,indent=2))
