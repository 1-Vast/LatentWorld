"""Origin-only and two-step controls on centered H/I reference arrays."""
import numpy as np

from uncertain import Edge, initial


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-10)
    return float(np.max(np.abs(a-b)))


def kernel(edge, query, variance):
    """Mean similarity at a common diagonal variance, without a query-bank tensor."""
    scale = np.sqrt(edge.length2 + variance)
    x, q = edge.x / scale, query / scale
    dist = np.maximum((q*q).sum(1)[:, None] + (x*x).sum(1) - 2*(q@x.T), 0.)
    return np.exp(-.5*(dist + np.log1p(variance/edge.length2).sum()))


def weights(edge, query, variance):
    gram = np.exp(-.5*edge.dist) + .5*np.eye(len(edge.x))
    return np.linalg.solve(gram, kernel(edge, query, variance).T).T


def kernel_compiled(edge, origin_linear, w, residual, variance):
    scale = np.sqrt(edge.length2+variance)
    linear, refs, x = origin_linear/scale, residual/scale, edge.x/scale
    cross = linear@x.T + w@(refs@x.T)
    low_rank = w@refs
    norm = np.sum(linear**2+2*linear*low_rank+low_rank**2,axis=1)
    dist = np.maximum(norm[:,None]+np.sum(x**2,axis=1)-2*cross,0.)
    return np.exp(-.5*(dist+np.log1p(variance/edge.length2).sum()))


def affine_transfer(first, second, q, w, rx, destination, variance, history):
    """Compile the tangent and precomputed support nonlinear residuals at the origin."""
    reference = w @ rx
    m0 = first.a*q
    k0 = kernel(second, np.zeros((1, q.shape[1])), variance)
    derivative = (second.x / (second.length2+variance))*k0.T

    def tangent(x):
        return ((x @ derivative.T)+k0) @ second.weight

    support = kernel(second, destination, variance) @ second.weight
    compensation = support-tangent(destination)
    linear = second.a*m0 + w @ (rx*second.a) + history
    linearized = linear + tangent(m0) + (reference @ derivative.T) @ second.weight
    transferred = linearized + w @ compensation
    labels = linear + w @ support
    # Anchor the derivative at the *forecast* middle at q=0, using the
    # derivative of w_X(q) as part of the compiled tangent.
    x = first.x
    w0 = weights(first, np.zeros((1, q.shape[1])), np.zeros(q.shape[1]))
    m_at_zero = w0 @ rx
    origin_k0 = kernel(first, np.zeros((1, q.shape[1])), np.zeros(q.shape[1]))
    dk = (q @ (x / first.length2).T)*origin_k0
    gram = np.exp(-.5*first.dist) + .5*np.eye(len(x))
    dm = m0 + np.linalg.solve(gram, dk.T).T @ rx
    k = kernel(second, m_at_zero, variance)
    jac = (second.x-m_at_zero)/(second.length2+variance)*k.T
    anchored = (m_at_zero+dm)*second.a + history + (k+dm@jac.T) @ second.weight
    return dict(transfer_labels=labels, transfer_affine=transferred, tangent_middle=linearized,
                tangent_origin=anchored)


def replay(q, pairs, banks, joined, active=True):
    """Build blind predictions from aligned or separately centered edge support."""
    (x, ml), (mr, y) = pairs
    first = banks[0].l
    second = banks[1]
    cut = first.step(initial(q),0)
    p = cut.p[0]
    close(cut.p, np.broadcast_to(p,cut.p.shape))
    close(cut.h,q)
    close(cut.c,np.zeros_like(q))
    close(cut.r,np.zeros_like(q))
    mix = .5 if joined and active else 0.
    edge = second.fuse(1.,mix)
    local = second.l.step(cut,1).v
    full = second.a.step(cut,1).v
    actual = edge.step(cut,1)
    base = edge.a*cut.v + edge.b*q
    m0 = first.a*q
    w = weights(first,q,0.)
    rx = ml-x*first.a
    z = kernel_compiled(edge,m0,w,rx,p)
    checks = dict(average=close(actual.v,(1.-mix)*local+mix*full),
                  compiled=close(actual.v,edge.a*m0+w@(rx*edge.a)+edge.b*q+z@edge.weight))
    out = dict(memory=actual.v,H=full,H_local=local)
    for move in ('linear','nonlinear'):
        m = m0 if move=='linear' else cut.v
        for spread in ('point','smooth'):
            v = 0. if spread=='point' else p
            out[f'kernel_{move}_{spread}'] = base+kernel(edge,m,v)@edge.weight
    checks['ablation_full'] = close(actual.v,out['kernel_nonlinear_smooth'])
    checks['first'] = close(cut.v,m0+w@rx)
    out.update(affine_transfer(first,edge,q,w,rx,ml,p,edge.b*q))
    out['chain_slope'] = m0*second.l.a
    if joined:
        endpoint = Edge(x,y)
        d = edge.a*first.a+edge.b
        target = y-mr*edge.a-x*edge.b
        w2 = weights(edge,cut.v,p)
        out['D_half'] = d*q+w@(y-d*x)
        out['D1'] = endpoint.step(initial(q),0).v
        out['local_D1_average'] = (local+out['D1'])/2
        checks['end_slopes'] = close(endpoint.a,second.a.a*first.a+second.a.b)
        checks['half_slope'] = close(d,(1.-mix)*second.l.a*first.a+mix*endpoint.a)
        checks['reweight'] = close(actual.v-out['D_half'],(w2-w)@target)
        checks['origin_shrinkage'] = close(out['D_half']-out['D1'],(d-endpoint.a)*(q-w@x))
        if active:
            checks['second_average'] = close(actual.v-out['local_D1_average'],
                                              .5*(w2-w)@(y-mr*second.a.a-x*second.a.b))
    else:
        checks['disconnected_local'] = close(actual.v,local)
    return out, cut.v, actual.p, checks


def channel_terms(panel,cfg,q,half,fresh):
    """Recover frozen K departures at each seed's own predicted cut."""
    import torch
    from channel import fused_step
    from channel_eval import ensemble, initial, one, prepare
    from pooled_eval import operators

    _,banks,features,_ = operators(panel,cfg)
    first,second = [prepare(bank,f) for bank,f in zip(banks,features)]
    f,edge = second
    n = len(q)
    z = edge[0].expand(n,-1,-1)
    pair = (z,*edge[1:])
    errors = []
    parts = []
    with torch.inference_mode():
        reference = torch.as_tensor(half,dtype=torch.float64)
        for net in ensemble(panel.name,fresh)['full']:
            cut = one(net,initial(q),first,0)
            u,v = net.gains(f.expand(n,-1),z,cut,'full')
            zero,unit = torch.zeros_like(u),torch.ones_like(u)
            pooled = fused_step(cut,pair,zero,zero,1,False,True)[0]
            local = fused_step(cut,pair,unit,zero,1,False,True)[0]
            full = fused_step(cut,pair,unit,unit,1,False,True)[0]
            k = fused_step(cut,pair,u,v,1,False,True)[0].numpy()
            fixed = (local+full)/2
            raw = torch.stack(((v-.5*u)*(full-local),(1-u)*(pooled-fixed),fixed-reference)).numpy()
            errors.append(close(k-half,raw.sum(0)))
            parts.append(np.concatenate((k[None],raw)))
    return np.mean(parts,axis=0),max(errors)
