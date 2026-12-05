"""Compile the selected factorization to a one-shot polynomial on origin features."""
import json
from pathlib import Path

import numpy as np

from data import Panel
from estimator import Ridge, Study, cross


def main():
    frozen=json.loads(Path("frozen.json").read_text())
    c=frozen["world"]
    assert all(c[k]==0 for k in ("shift","within_state","nonlinear","readout_state","align"))
    p=Panel()
    s=Study(p)
    ids=p.dev
    world=s.fit(c,ids)
    # Compile first-stage coefficients using the training midpoint supervision.
    q=np.column_stack([p.lines,s.t,c["context"]*p.lines*s.t,s.t**2/(1+.4*s.t)])
    if c["shape"]>=2:q=np.column_stack([q,np.exp(-((s.t-1.45)/.7)**2)])
    xx=s.x[:,:c["origins"]]
    raw=np.column_stack([q,xx,c["within"]*s.within[:,:c["origins"]],c["quad"]*np.tanh(xx)**2,c["interaction"]*cross(xx,p.lines)])
    w=p.weights(ids)
    ref=Ridge(q[ids],p.m[ids],w,12.)
    first=Ridge(raw[ids],p.m[ids]-ref(q[ids]),w,c["alpha"])
    scaled=first.coef/first.scale[:,None]
    A=np.vstack([first.mean-first.center@scaled,scaled])
    M=(A/world.projection.std)@world.projection.basis*c["strength"]
    # In deployment every argument is pre-treatment or scheduled.
    phi=np.column_stack([np.ones(len(raw)),raw])
    out=world.common.copy()
    kw={}
    k=M.shape[1]
    for a,head in enumerate(world.models):
        w=head.coef/head.scale
        linear=M@w[:k]
        interacting=M@w[k:3*k].reshape(k,2)*c["origin_cross"]
        quadratic=(M*w[3*k:4*k])@M.T*c["modulate"]
        timed=M@w[4*k:5*k]*c["timing"]
        gain=c["shrink"]
        correction=phi@linear+((phi@interacting)*s.x[:,:2]).sum(axis=1)
        correction+=np.einsum("ni,ij,nj->n",phi,quadratic,phi)+(phi@timed)*s.t[:,0]
        out[:,a]+=gain*correction
        for name,coef in (("linear",linear),("interaction",interacting),("quadratic",quadratic),("timed",timed)):
            kw[f"{a}_{name}"]=coef
    np.savez_compressed("compiled-direct-weights.npz",**kw)
    error={name:float(np.abs(out[i]-world.open[i]).max()) for name,i in
           [("Howard_development",ids),("Howard_serial",p.serial),("Yang",p.yang)]}
    assert max(error.values())<1e-10
    Path("collapse.json").write_text(json.dumps(dict(rows=len(p.y),counterfactual_actions=2,max_difference=error),indent=2))
    print(error)


if __name__=="__main__":main()
