"""Continue an axis-conditioned state on the same held registrations as J."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from channel import KINDS,fused_step
from evaluate_g import seal
from family_tasks import family
from fit_channel import read
from forecast import exchange
from moment_eval import data
from pooled import core_arrays
from pooled_eval import operators
from score import main as score,verify
from sources import TRAIN


@lru_cache(None)
def ensemble(name,fresh):
    hold = 'none' if fresh else family(name)
    nets = {kind:read(hold,kind) for kind in KINDS}
    if fresh:
        nets['no_blood'] = read('blood','full')
    return nets


def prepare(bank,f):
    return torch.as_tensor(f,dtype=torch.float64)[None],tuple(
            torch.from_numpy(x)[None] for x in core_arrays(bank))


def initial(x):
    m = torch.as_tensor(x,dtype=torch.float64)
    return (m,)+(torch.zeros_like(m),)*4


def one(net,state,inputs,j,kind='full',ratio=None,point=False):
    f,edge = inputs
    n = state[0].shape[0]
    f = f.expand(n,-1)
    z = edge[0].expand(n,-1,-1)
    u,v = net.gains(f,z,state,kind)
    if ratio is not None:
        v = u*ratio
    pair = (z,*edge[1:])
    return fused_step(state,pair,u,v,j,point or kind=='point',False)


@torch.inference_mode()
def forecast(q,steps,direct,models):
    start = initial(q)
    draws,traces,cuts = defaultdict(list),[],[]
    for kind,nets in models.items():
        if kind=='direct' and direct is None:
            continue
        for net in nets:
            if kind=='direct':
                draws[kind].append(one(net,start,direct,0,kind)[0])
                continue
            route = [start]
            for j,s in enumerate(steps):
                route.append(one(net,route[-1],s,j,kind))
            end = route[-1]
            assert all(x.isfinite().all() for x in end)
            if kind!='point':
                assert (end[2]>0).all() and (end[2]*end[4]-end[3]**2>=-1.e-8).all()
            draws['memory' if kind=='full' else kind].append(end[0])
            if kind!='full':
                continue
            # Retain means and variances at every step for all seeds.
            traces.append(torch.stack([torch.stack((s[0],s[2]),1) for s in route[1:]],1))
            cuts.append(route[1])
            j = len(steps)-1
            last = steps[-1]
            before = route[-2]
            if direct is not None and j>=1:
                for name,ratio in [('v_zero',0.),('v_half',.5)]:
                    draws[name].append(one(net,before,last,j,ratio=ratio)[0])
                if j==1:
                    reset = (before[0],torch.zeros_like(before[1]),before[2],before[3],before[4])
                    draws['zero_history'].append(one(net,reset,last,j)[0])
            frozen = start
            for i,s in enumerate(steps):
                frozen = one(net,frozen,s,i,point=True)
            draws['no_uncertainty'].append(frozen[0])
    return draws,torch.stack(traces,1).numpy(),cuts


@torch.inference_mode()
def predict(p,cfg,te,nets):
    cols = cfg['cols']
    blocks = p.block
    assert not set(blocks[te])&set(blocks[np.concatenate(cfg['supports'])])
    mu,banks,f,direct = operators(p,cfg)
    steps = [prepare(b,r) for b,r in zip(banks,f)]
    q = p.x[te,cols[0]]-mu[0]
    endpoint = prepare(*direct) if direct is not None else None
    draws,traces,cuts = forecast(q,steps,endpoint,nets)
    if len(steps)==2 and endpoint is not None:
        group = p.group[te] if p.name in TRAIN else np.zeros(len(te))
        moved = torch.as_tensor(exchange(q,group,p.who[te]),dtype=torch.float64)
        # Only measured restarts get the query's actual middle.
        s = initial(p.x[te,cols[1]]-mu[1])
        for net,local,cut in zip(nets['full'],nets['local'],cuts):
            for name,state in [('refresh',(s[0],cut[1],*s[2:])),
                               ('swap_history',(s[0],moved,*s[2:])),
                               ('swap_h_blind',(cut[0],moved,*cut[2:]))]:
                draws[name].append(one(net,state,steps[-1],1)[0])
            draws['reset'].append(one(local,s,steps[-1],1,'local')[0])
    out = {k:torch.stack(v).mean(0).numpy() for k,v in draws.items()}
    np.testing.assert_allclose(traces[:,:,-1,0].mean(1),out['memory'],atol=1.e-12)
    return out,mu,traces


def case(src,prior,p,folders,small,nets):
    cfgs = json.loads(src.with_suffix('.json').read_text())
    with np.load(src) as z:
        meta = {k:z[k] for k in ('task','unit','group','row')}
        if small:
            reader,center = z['reader'],z['held_mean']
    stores = [defaultdict(list) for _ in folders]
    for j,cfg in enumerate(cfgs):
        te = meta['row'][meta['task']==j]
        out,mu,trace = predict(p,cfg,te,nets)
        stores[0]['trajectory'].append(trace)
        for i,d in enumerate(stores):
            loc = center[j] if i else mu
            for k,v in out.items():
                d['y_'+k].append((v@reader[j] if i else v)+loc[-1])
            v = trace[:,:,0,0].mean(1)
            d['mid'].append((v@reader[j] if i else v)+loc[1])
    for d,h,dest in zip(stores,prior,folders):
        result = {k:np.concatenate(v) for k,v in d.items()}
        with np.load(h/src.name) as z:
            for key,value in meta.items():
                np.testing.assert_array_equal(value,z[key])
            result.update(**meta,target=z['target'],truth_mid=z['truth_mid'],base_mid=z['mid'])
            for k in ('memory','local','direct','constant','half','I','I_direct','H','H_direct','G','B',
                      'stage','persist','tuned_path','tuned_direct','decay','direct_8','direct_65'):
                if 'y_'+k in z:
                    label = {'memory':'J','local':'J_local','direct':'J_direct','constant':'J_constant'}.get(k,k)
                    result['y_'+label] = z['y_'+k]
        np.savez(dest/src.name,**result)
    print(src,flush=True)


def run(role):
    torch.set_num_threads(1)
    root=Path('studies')
    fresh=role in ('new','clock')
    for small in ([False] if role=='clock' else [False,True]):
        axes = ['l','h'] if small else ['']
        origin = root/(role+axes[0] if fresh else 'g'+axes[0]+role)
        prior = [root/('j'+code+role) for code in axes]
        for d in [origin,*prior]:
            verify(d)
        dest = [root/('k'+code+role) for code in axes]
        for d in dest:
            d.mkdir(exist_ok=False)
        for path in sorted(origin.glob('*.npz')):
            name,j,_ = path.stem.split('-')
            panel = data(name,int(j),small,fresh)
            case(path,prior,panel,dest,small,ensemble(name,fresh))
        for d in dest:
            seal(d)
            score(d,d.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('role',choices=['dev','test','transfer','new','clock'])
    run(ap.parse_args().role)
