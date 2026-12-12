"""Apply a frozen controller on each edge without using query futures."""
from collections import defaultdict
import numpy as np
import torch

from conditional import KINDS
from fit_conditional import read
from fit_spectral import normalize
from forecast import exchange
from sources import TRAIN
from spectral import start


def load_fit(exclude):
    return {k:read(exclude,k) for k in KINDS}


def walk(x,edges,ablation=''):
    v,h = start(x)
    path = []
    for edge in edges:
        alpha = 0. if ablation=='memoryless' else edge.alpha
        v,h = edge.step((v,h),alpha,ablation=='hollow')
        path.append((v,h))
    return path


def measured(cut,edges,x,mid,swap):
    first,last = edges
    v,h = cut
    conditioned = first.conditional(x,mid,first.alpha)
    states = dict(refresh=(mid,h),reset=start(mid),swap_history=(mid,swap(h)),
                  swap_h_blind=(v,swap(h)),swap_state=(swap(v),swap(h)),conditional=(mid,conditioned))
    return {k:last.step(s,last.alpha)[0] for k,s in states.items()}


@torch.no_grad()
def predict(p,cfg,te,models):
    cols = cfg['cols']
    sets = [np.asarray(t) for t in cfg['supports']]
    blocks = p.block
    assert not set(blocks[np.concatenate(sets)]) & set(blocks[te])
    paired = all(np.array_equal(t,sets[0]) for t in sets)
    ref,scales = normalize(p,cols,sets)
    q = (p.x[te,cols[0]]-ref[0])/scales[0]
    def data(t,i,j):
        a,b = cols[i],cols[j]
        return p.x[t,a],p.x[t,b],np.mean(p.time[t,b]-p.time[t,a]),scales[i],scales[j]
    args = [data(t,j,j+1) for j,t in enumerate(sets)]
    out,paths,parameters,branches = defaultdict(list),[],[],[]
    max_delta = {'norm_excess':0.,'hollow_identity':0.,'third_identity':0.}
    for kind,nets in models.items():
        if kind=='direct' and not paired:
            continue
        for net in nets:
            if kind=='direct':
                edge = net.edge(*data(sets[0],0,-1),kind)
                out['direct_fit'].append(edge.step(start(q),0.)[0])
                continue
            edges = [net.edge(*a,kind) for a in args]
            traj = walk(q,edges,kind)
            if kind!='curriculum':
                out[kind].append(traj[-1][0])
                continue
            branches.append(edges)
            paths.append(traj)
            parameters.append([[e.r,e.alpha,e.penalty] for e in edges])
            out['memory'].append(traj[-1][0])
            shut = walk(q,edges,'hollow')
            err = np.max(np.abs(shut[1][0]-traj[1][0]))
            max_delta['hollow_identity'] = max(max_delta['hollow_identity'],float(err))
            assert err<1.e-10
            if len(edges)>=3:
                first,second,third = edges[:3]
                def cross(e):
                    return np.sign(e.r)*np.sqrt(e.alpha*abs(e.r)*(1-abs(e.r)))
                expected = third.right.residual(first.left.residual(q))
                expected *= cross(first)*cross(third)*(1-second.alpha*abs(second.r))
                diff = np.max(np.abs(traj[2][0]-shut[2][0]-expected))
                max_delta['third_identity'] = max(max_delta['third_identity'],float(diff))
                assert diff<1.e-9
            norm = np.sum(q*q,1)
            for v,h in traj:
                now = np.sum(v*v+h*h,1)
                excess = np.max((now-norm)/np.maximum(1.,norm))
                max_delta['norm_excess'] = max(max_delta['norm_excess'],float(excess))
                assert excess<1.e-8
                norm = now
            out['no_return'].append(shut[-1][0])
            out['no_state'].append(walk(q,edges,'memoryless')[-1][0])
            out['skip'].append(walk(q,edges[-1:])[-1][0])
            if paired:
                edge = net.edge(*data(sets[0],0,-1))
                out['direct_edge'].append(edge.step(start(q),0.)[0])
    # The blind loop is complete. Only this part accesses an observed query cut.
    if len(sets)==2:
        g = p.group[te] if p.name in TRAIN else np.zeros(len(te))
        swap = lambda u: exchange(u,g,p.who[te])
        mid = (p.x[te,cols[1]]-ref[1])/scales[1]
        for path,edges in zip(paths,branches):
            for k,v in measured(path[0],edges,q,mid,swap).items():
                out[k].append(v)
    predictions = {k:np.mean(v,0)*scales[-1] for k,v in out.items()}
    trajectory = np.stack(paths,axis=3).transpose(2,0,1,3,4)
    meta = dict(scales=scales.tolist(),parameters=parameters,errors=max_delta)
    return predictions,trajectory,ref,meta
