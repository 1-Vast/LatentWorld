"""Exact integrated relaxation. Features have the last axis, times end in a singleton."""
import numpy as np
import torch

dot=lambda a,b:(a*b).sum(dim=-1,keepdim=True)


def factors(rate,t):
    # All fitted rates have a positive lower bound, in inverse days.
    diff=-torch.expm1(-rate*t)
    j=diff/rate
    return 1-diff,j,(t-j)/rate


def step(y,h,t,gamma,kappa,u,b):
    """One full segment, including components in directions outside span(u)."""
    e,j,l=factors(gamma,t)
    f,m,n=factors(kappa,t)
    alpha=dot(u,h)
    beta=dot(u,b)
    inc=j*h+l*b+u*((m-j)*alpha+(n-l)*beta)
    return y+inc[...,:y.shape[-1]],e*h+j*b+u*((f-e)*alpha+(m-j)*beta)


def visible(y,v,t,gamma,kappa,k,b):
    """A visible start with zero private memory. Return private coordinate along r."""
    e,j,l=factors(gamma,t)
    f,m,n=factors(kappa,t)
    z=dot(k,v)
    w=dot(k,b)
    acc=(f-e)*z+(m-j)*w
    s=(1-dot(k,k)).sqrt()
    return y+j*v+l*b+k*((m-j)*z+(n-l)*w),e*v+j*b+k*acc,s*acc,k*s*(m-j)


def compiled(v,t1,t2,gamma,a,b,g):
    """Direct two-segment output. No latent orientation is estimated within segment one."""
    y,m,psi,_=visible(0.,v,t1,gamma,*a)
    base,_,_,sens=visible(y,m,t2,gamma,*b)
    return base+sens*psi*g,base,sens*psi


def pair_interval(alpha,beta):
    half=np.sqrt(np.clip((1-alpha**2)*(1-beta**2),0,None))
    return alpha*beta-half,alpha*beta+half


def triple_interval(c,a,b,d,e):
    """Sharp extrema of c+a*x+b*y+d*z+e*x*y on 3-by-3 correlation matrices.

    Return objective and one attaining residual correlation triple per endpoint.
    The residual block can use at least two dimensions. x=ab, y=bc, z=ac.
    """
    q=np.array([b*b+d*d,2*b*(d+e),(d+e)**2-d*d])
    # The derivative of a*x ± sqrt(q) vanishes only at 4 a^2 q = (q')^2.
    eq=4*a*a*q-np.convolve([q[1],2*q[2]],[q[1],2*q[2]])
    candidates=[-1.,0.,1.]
    for poly in (eq,q):
        for r in np.polynomial.polynomial.polyroots(poly):
            if abs(r.imag)<1.e-6 and -1<r.real<1:
                candidates.append(float(r.real))
    values=[]
    for x in candidates:
        t=np.sqrt(max(0.,1-x*x))
        w=b+(d+e)*x
        n=np.hypot(w,d*t)
        for side in (-1.,1.):
            y,r=(side*w/n,side*d*t/n) if n else (0.,1.)
            z=x*y+t*r
            values.append((c+a*x+b*y+d*z+e*x*y,x,y,z))
    return min(values),max(values)


def anchor_triple(coeff,alpha):
    """Lift conditional extrema after conditioning on the same reference action."""
    c,a,b,d,e=coeff
    p,q,r=alpha
    i,j,k=np.sqrt(np.maximum(0.,1-np.asarray(alpha)**2))
    bound=triple_interval(c+a*p*q+b*q*r+d*p*r+e*p*q*q*r,
                          i*j*(a+e*q*r),j*k*(b+e*p*q),i*k*d,e*i*j*j*k)
    return [(v,p*q+i*j*x,q*r+j*k*y,p*r+i*k*z) for v,x,y,z in bound]
