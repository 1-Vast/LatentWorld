"""Physical integration, conditional bounds and observational equivalences. No assay targets."""
from itertools import product

import numpy as np
import torch
from torch.autograd import grad

from gram_state import anchor_triple,compiled,factors,pair_interval,step,visible
from sources import write

torch.set_default_dtype(torch.float64)
torch.manual_seed(419)
rng=np.random.default_rng(61)
T=torch.as_tensor
errors={}


def check(name,a,b,tol=2.e-10):
    delta=float(torch.max(torch.abs(T(a)-T(b))).detach())
    errors[name]=max(errors.get(name,0),delta)
    assert delta<tol,(name,delta)


def pad(x,n):
    return torch.cat((x,x.new_zeros(n)))


def full(gamma,a,r):
    rate,k,b=a
    return gamma,rate,torch.cat((k,(1-k@k).sqrt()*r)),pad(b,len(r))


def exact(y,h,t,gamma,kappa,u,b):
    d,m=len(y),len(h)
    A=torch.zeros(m+d+1,m+d+1)
    A[:d,d:2*d]=torch.eye(d)
    A[d:-1,d:-1]=-gamma*torch.eye(m)-(kappa-gamma)*torch.outer(u,u)
    A[d:-1,-1]=b
    out=torch.matrix_exp(A*t)@torch.cat((y,h,torch.ones(1)))
    return out[:d],out[d:-1]


def check_path(d):
    args=[torch.randn(n,requires_grad=True) for n in (1,1,1,d,d,d,d,d,3,3,1,1)]
    c,p,q,v,a,b,k,l,o,u,t,s=args
    g=c.sigmoid()+.2
    r=o/o.norm()
    z=u/u.norm()
    t,s=t.sigmoid()*2,s.sigmoid()*2
    A=p.sigmoid()+.06,k/(1+k.norm()),a
    B=q.sigmoid()+.05,l/(1+l.norm()),b
    aa=full(g,A,r)
    bb=full(g,B,z)
    origin=(torch.zeros_like(v),pad(v,3))
    state=step(*origin,t,*aa)
    check('identity',torch.cat(step(*origin,0.,*aa)),torch.cat(origin))
    check('semigroup',torch.cat(step(*state,s,*aa)),torch.cat(step(*origin,t+s,*aa)))
    check('source_hidden_free',state[0],step(*origin,t,*full(g,A,z))[0])
    out=step(*state,s,*bb)[0]
    val,ref,coef=compiled(v,t,s,g,A,B,r@z)
    oracle=exact(*exact(*origin,t,*aa),s,*bb)[0]
    check('compile',out,val)
    check('generator',val,oracle)
    check('reset',ref,step(state[0],pad(state[1][:d],3),s,*bb)[0])
    check('zero_time',state[0],compiled(v,t,0.,g,A,B,r@z)[0])
    check('same_action',step(*origin,t+s,*aa)[0],compiled(v,t,s,g,A,A,1.)[0])
    U=torch.linalg.qr(torch.randn(3,3))[0]
    rotated=step(*origin,t,*full(g,A,U@r))
    check('joint_rotation',out,step(*rotated,s,*full(g,B,U@z))[0])
    check('signed',out,step(*state,s,*full(g,(B[0],-B[1],b),-z))[0])
    for x,y in zip(grad(val.sum(),args,retain_graph=True),grad(oracle.sum(),args)):
        check('gradient',x,y)
    return float(coef.norm().detach())


def angles(alpha,x):
    # r0 is the first coordinate. Only the 3-dimensional residual can rotate.
    e=torch.eye(4)
    a,b,c=alpha
    r=e[1]*x+(1-x*x).sqrt()*e[2]
    return [a*e[0]+(1-a*a).sqrt()*r,b*e[0]+(1-b*b).sqrt()*e[1],c*e[0]+(1-c*c).sqrt()*e[3]]


def three():
    d=2
    k=torch.randn(3,d)
    actions=[(p,row/(.2+row.norm()),torch.randn(d)) for p,row in zip([.3,1.2,3.],k)]
    v=torch.randn(d)
    g=.7
    times=T([1.,2.,.5])
    def oracle(rs):
        state=(torch.zeros(d),pad(v,4))
        for t,A,r in zip(times,actions,rs):
            state=step(*state,t,*full(g,A,r))
        return state[0][0]
    e=torch.eye(4)
    c=oracle(e[:3])
    a=oracle([e[0],e[0],e[1]])-c
    b=oracle([e[0],e[1],e[1]])-c
    j=oracle([e[0],e[1],e[0]])-c
    w=oracle([e[0]]*3)-c-a-b-j
    alpha=T(rng.uniform(-1,1,3))
    p,q,r=alpha
    low,high=pair_interval(float(p),float(q))
    for side,end in zip([-1.,1.],[low,high]):
        left,right,other=angles(alpha,T(side))
        check('pair_bound',left@right,end)
        check('anchor_invariance',left@e[0],p)
    ll,hh=anchor_triple(np.asarray([c,a,b,j,w]),alpha.numpy())
    for end,x,y,z in (ll,hh):
        H=T([[1.,*alpha],[p,1.,x,z],[q,x,1.,y],[r,z,y,1.]])
        vals,vecs=torch.linalg.eigh(H)
        assert vals.min()>-1.e-8
        U=vecs*vals.clamp(min=0.).sqrt()
        check('triple_bound',oracle(U[1:]),end)
    for _ in range(6):
        Q=torch.randn(3,3)
        Q/=Q.norm(dim=-1,keepdim=True)
        R=torch.cat((alpha[:,None],(1-alpha[:,None]**2).sqrt()*Q),1)
        x,y,z=R[0]@R[1],R[1]@R[2],R[0]@R[2]
        obs=oracle(R)
        check('triple_polynomial',obs,c+a*x+b*y+j*z+w*x*y)
        assert ll[0]-1.e-10<=obs<=hh[0]+1.e-10
    return float(hh[0]-ll[0])


def third_gap():
    v=T([1.])
    start=(0*v,pad(v,2))
    rs=torch.eye(2)
    def run(flip,path,times):
        state=start
        g,p=(2.,1.) if flip else (1.,2.)
        for arm,t in zip(path,times):
            state=step(*state,T(t),*full(g,(p,T([.5**.5]),0*v),rs[arm]))
        return state[0][0]
    for m in (1,2):
        for path in product(range(2),repeat=m):
            for times in product([.25,.5,1.,2.],repeat=m):
                check('short_agreement',run(1,path,times),run(0,path,times))
    path=(0,1,0)
    a,b=map(lambda i:run(i,path,[1.]*3),[0,1])
    exp1,j1,_=factors(T(1.),1.)
    exp2,j2,_=factors(T(2.),1.)
    check('third_gap',b-a,.25*(j2-j1)*(exp2-exp1)**2)
    assert abs(a-b)>.001
    return [float(a),float(b)]


def delay_witness():
    # Exactly the same single-action curves, and the same forward calibrated wait.
    # Choose b0 so that the hidden component vanishes only at the training wait.
    g,p,q=T(1.),T(2.),T(.3)
    eg,jg,_=factors(g,1.)
    ep,jp,_=factors(p,1.)
    v=T([1.])
    A=p,T([.7]),-v*(ep-eg)/(jp-jg)
    B=q,T([.5]),-.3*v
    def forecast(a,b,t):
        return [float(compiled(v,T(t),T(1.),g,a,b,x)[0]) for x in (-1.,1.)]
    match=forecast(A,B,1.)
    check('unexcited_wait',*match)
    other=forecast(A,B,2.)
    reverse=forecast(B,A,1.)
    assert abs(np.diff(other)[0])>.0001 and abs(np.diff(reverse)[0])>.0001
    return dict(registered=match,new_wait=other,reverse=reverse)


if __name__=='__main__':
    coefs=[check_path(d) for d in [1,2,4]*8]
    width=[three() for _ in range(100)]
    result=dict(paths=len(coefs),triple_boxes=len(width),max_width=max(width),
                third=third_gap(),wait=delay_witness(),errors=errors)
    write('evidence/gram_check.json',result)
    print(result)
