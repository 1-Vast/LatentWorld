"""Small independent checks of the population operator. Run from EM12, no assay data."""
from itertools import permutations, product
from pathlib import Path

import numpy as np
import torch

from sources import sha,write
from ustat_state import State,bernstein,compose,initial,mass,permute,read,rna,step,two_step


def array(x):
    return x.detach().cpu().numpy()


def moments(x):
    # Independent brute force over ordered samples of distinct indices.
    result = []
    for r in range(1,5):
        total = np.zeros((4,)*r)
        count = 0
        for idx in permutations(range(len(x)),r):
            outer = x[idx[0]]
            for j in idx[1:]:
                outer = np.multiply.outer(outer,x[j])
            total += outer
            count += 1
        result.append(total/count)
    return result


def tables(logits,p):
    rows = np.exp(logits-logits.max(1,keepdims=True))
    rows /= rows.sum(1,keepdims=True)
    C = np.empty((4,4,4))
    for row,(i,j) in zip(rows,zip(*np.triu_indices(4))):
        C[i,j] = C[j,i] = row
    A = C[np.arange(4),np.arange(4)]
    return A,C,(1-p)*(A[:,None]+A[None,:])/2+p*C


def advance(state,logits,p):
    """Enumerate arity strings. No cyclic tensor contractions used by step()."""
    A,C,_ = tables(logits,p)
    out = []
    for r in range(1,5):
        value = np.zeros((4,)*r)
        for arity in product((1,2),repeat=r):
            n = sum(arity)
            if n>4:
                continue
            factor = 1.
            expr = 'ijkl'[:n]
            terms = [state[n-1]]
            j = 0
            for name,arity_j in zip('abcd',arity):
                expr += ','+'ijkl'[j:j+arity_j]+name
                terms.append(A if arity_j==1 else C)
                factor *= (1-p) if arity_j==1 else p
                j += arity_j
            value += factor*np.einsum(expr+'->'+'abcd'[:r],*terms)
        out.append(value)
    return out


def exact_root(x,f,g,p):
    F,G = tables(f,p)[2],tables(g,p)[2]
    def pair(a,b,K):
        return np.einsum('i,j,ijk->k',a,b,K)
    values = [pair(pair(x[i],x[j],F),pair(x[k],x[l],F),G)
              for i,j,k,l in permutations(range(len(x)),4)]
    return np.mean(values,0)


def relabel(logits,order):
    table = tables(array(logits[0]),.25)[1]
    table = table[np.ix_(order,order,order)]
    return torch.from_numpy(np.log(table[np.triu_indices(4)]))[None]


def comparison(dtype):
    tol = 3.e-6 if dtype==torch.float32 else 1.e-11
    x,f,g = (torch.randn(*shape,dtype=dtype) for shape in ((2,6,4),(2,10,4),(2,10,4)))
    valid = torch.tensor([[1,0,1,1,0,1],[0,1,1,1,1,1]],dtype=torch.bool)
    cells = x.softmax(-1).masked_fill(~valid[...,None],float('nan'))
    init = initial(cells,valid)
    reordered = initial(cells.flip(1),valid.flip(1))
    errors = []
    def check(left,right):
        diff = float(np.max(np.abs(array(left)-right)))
        assert np.isfinite(diff) and diff<=tol,(dtype,diff)
        errors.append(diff)
    for u,v in zip(init,reordered):
        check(u,array(v))
    for p in (0.,.25,1.):
        cut,end = two_step(init,f,g,p)
        direct_cut,direct = two_step(init,f,g,p,direct=True)
        for u,v in zip(direct_cut,cut):
            check(u,array(v))
        for u,v in zip(direct,step(init,g,p)):
            check(u,array(v))
        check(mass(end),np.ones(2))
        check(bernstein(init,compose(f,g,p),probs=True),array(read(end)))
        for b in range(2):
            xi = array(cells[b,valid[b]]).astype(float)
            ref = moments(xi)
            for got,logits in ((init,None),(cut,f),(end,g)):
                if logits is not None:
                    ref = advance(ref,array(logits[b]).astype(float),p)
                for u,v in zip(got,ref):
                    check(u[b],v)
                    assert (u[b]>=0.).all()
            check(read(end)[b],exact_root(xi,array(f[b]).astype(float),array(g[b]).astype(float),p))
    order = [2,0,3,1]
    start = State(*(m[:1] for m in init))
    shifted = permute(start,order)
    permuted = initial(cells[:1,:,order],valid[:1])
    for u,v in zip(shifted,permuted):
        check(u,array(v))
    cut = step(start,f[:1])
    aligned = step(shifted,relabel(f,order).to(dtype))
    for u,v in zip(aligned,permute(cut,order)):
        check(u,array(v))
    gap = (read(step(permute(cut,order),g[:1]))-read(step(cut,g[:1]))).abs().max().item()
    assert gap>1.e-7
    anchors = torch.randn(4,64,dtype=dtype)
    base = torch.randn(2,64,dtype=dtype)
    check(rna(init,anchors,base,read(init)),array(base))
    check(rna(init,anchors.expand(2,-1,-1)),array(read(init)@anchors))
    check(rna(read(init),anchors),array(rna(init,anchors)))
    return dict(checks=len(errors),max_abs=max(errors),broken_alignment=gap)


def mass_check():
    # A homogeneous input makes the full population answer available at every depth.
    x = torch.tensor([.1,.2,.3,.4],dtype=torch.double)
    state = initial(x.expand(1,6,4))
    full = array(x)
    distribution = np.array([0.,1.])
    rows = []
    p = .25
    for depth in range(1,9):
        logits = torch.randn(1,10,4,dtype=torch.double)
        state = step(state,logits,p)
        full = np.einsum('i,j,ijk->k',full,full,tables(array(logits[0]),p)[2])
        twice = np.convolve(distribution,distribution)
        twice[:len(distribution)] = p*twice[:len(distribution)]+(1-p)*distribution
        twice[len(distribution):] *= p
        distribution = twice
        power = np.ones(1)
        for u in state:
            power = np.convolve(power,distribution)
            np.testing.assert_allclose(u.sum().item(),power[:5].sum(),atol=1.e-12,rtol=0)
        tv = float(abs(array(read(state))[0]-full).sum()/2)
        loss = 1.-mass(state).item()
        assert tv<=loss+1.e-12
        rows.append(dict(depth=depth,tv=tv,omitted=loss))
    return rows


def counting_example():
    # Deterministic AND on cells of type one. Exactly four independent draws.
    cells = torch.tensor(list(product((0,1),repeat=4)))
    state = initial(torch.nn.functional.one_hot(cells,4).double())
    logits = torch.full((16,10,4),-torch.inf,dtype=torch.double)
    logits[:,:,0] = 0.
    logits[:,4,0],logits[:,4,1] = -torch.inf,0.
    mid,end = two_step(state,logits,logits,1.)
    expected = read(end)[:,1].mean().item()
    naive = (read(state)[:,1]**4).mean().item()
    np.testing.assert_allclose([expected,naive],[1./16,680./4096],atol=1.e-14,rtol=0)
    assert mass(step(end,logits,1.)).sum().item()==0.
    for call in (lambda:read(step(end,logits,1.)),lambda:initial(torch.ones(1,3,4)/4)):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError('an unsupported observation budget was accepted')
    return dict(exact=expected,plug_in=naive,first=read(mid)[:,1].mean().item())


def gradients(dtype):
    shape = [(2,5,4),(2,10,4),(2,10,4),(2,35,4)]
    values = tuple(torch.randn(*s,dtype=dtype,requires_grad=True) for s in shape)
    x,f,g,direct = values
    vec = torch.randn(2,4,dtype=dtype)
    def root(x,f,g,mode):
        start = initial(x.softmax(-1))
        if mode=='bernstein':
            return bernstein(start,compose(f,g),probs=True)
        return read(two_step(start,f,g,direct=mode=='reset')[1])
    def derivative(mode):
        return torch.autograd.grad((root(x,f,g,mode)*vec).sum(),(x,f,g),allow_unused=True)
    a,b = derivative('advance'),derivative('bernstein')
    error = max(float((u-v).abs().max()) for u,v in zip(a,b))
    assert error<(1.e-11 if dtype==torch.double else 5.e-6)
    assert a[1].abs().max()>1.e-9 and derivative('reset')[1] is None
    def objective(x,f,g,w):
        start = initial(x.softmax(-1))
        mid,end = two_step(start,f,g)
        deep = step(end,f)
        return ((read(deep)+bernstein(start,w))*vec).sum()+mid.u2.square().sum()
    grads = torch.autograd.grad(objective(*values),values)
    assert all(torch.isfinite(v).all() and v.abs().max()>1.e-9 for v in grads)
    report = dict(compiled_gradient_error=error,gradient_norms=[float(v.norm()) for v in grads])
    if dtype==torch.double:
        worst = 0.
        for j,grad in enumerate(grads):
            direction = torch.randn_like(grad)
            moved = list(values)
            eps = 1.e-5
            moved[j] = values[j]+eps*direction
            plus = objective(*moved).item()
            moved[j] = values[j]-eps*direction
            minus = objective(*moved).item()
            worst = max(worst,abs((plus-minus)/(2*eps)-(grad*direction).sum().item()))
        assert worst<1.e-7
        report['finite_difference_error'] = worst
    return report


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1741)
    results = dict(example=counting_example(),mass=mass_check(),torch=str(torch.__version__),
                   files={name:sha(Path(name)) for name in ('ustat_state.py','ustat_check.py')})
    for dtype in (torch.float64,torch.float32):
        results[str(dtype)] = dict(implementation=comparison(dtype),autograd=gradients(dtype))
    write('evidence/ustat_checked.json',results)


if __name__=='__main__':
    run()
