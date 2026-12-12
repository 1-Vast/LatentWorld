"""Apply shared gains to a registered trajectory without reading query futures."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_g import seal
from family_tasks import family
from fit_pooled import read
from fit_spectral import normalize
from forecast import exchange
from moment_eval import data,walk
from pooled import KINDS,descriptor
from score import main as score,verify
from sources import TRAIN,write
from trust import Candidates
from uncertain import initial


@lru_cache(None)
def models(name,fresh=False):
    exclude = 'none' if fresh else family(name)
    result = {kind:read(exclude,kind) for kind in KINDS}
    if fresh:
        result['no_blood'] = read('blood','full')
    return result


def operators(p,cfg):
    cols = cfg['cols']
    sets = [np.asarray(t) for t in cfg['supports']]
    joined = all(np.array_equal(t,sets[0]) for t in sets)
    mu,_ = normalize(p,cols,sets)
    history,banks,features = [],[],[]
    for j,t in enumerate(sets):
        x,y = p.x[t,cols[j]],p.x[t,cols[j+1]]
        a = x-x.mean(0)
        bank = Candidates(a,y-y.mean(0),np.mean(history,0) if joined and j else None)
        banks.append(bank)
        features.append(descriptor(x,y,j,bank))
        history.append(a)
    direct = None
    if joined:
        x,y = p.x[sets[0],cols[0]],p.x[sets[0],cols[-1]]
        bank = Candidates(x-mu[0],y-mu[-1],None)
        direct = (bank,descriptor(x,y,len(sets)-1,bank))
    return mu,banks,np.stack(features),direct


def gates(model,kind,f):
    u,v = model.gains(torch.as_tensor(f,dtype=torch.float64),kind)
    return np.stack((u.numpy(),v.numpy()),-1)


@torch.inference_mode()
def predict(p,cfg,te,models,ablate=True):
    cols = cfg['cols']
    blocks = p.block
    assert not set(blocks[te])&set(blocks[np.concatenate(cfg['supports'])])
    mu,banks,f,direct = operators(p,cfg)
    q = p.x[te,cols[0]]-mu[0]
    origin = initial(q)
    draws,traces,record = defaultdict(list),[],defaultdict(list)
    preserved = []
    for kind,nets in models.items():
        if kind=='point' and not ablate:
            continue
        for net in nets:
            if kind=='direct':
                if direct is not None:
                    bank,fd = direct
                    u,v = gates(net,kind,fd)
                    record[kind].append([u,v])
                    draws[kind].append(bank.fuse(u,v).step(origin,0).v)
                continue
            uv = gates(net,kind,f)
            record[kind].append(uv.tolist())
            fitted = [b.fuse(*pair) for b,pair in zip(banks,uv)]
            path = walk(q,fitted,point=kind=='point')
            draws['memory' if kind=='full' else kind].append(path[-1].v)
            if kind=='local' and ablate:
                preserved.append(fitted[-1])
            if kind!='full':
                continue
            traces.append(np.stack(path).transpose(2,0,1,3))
            if not ablate:
                continue
            draws['no_uncertainty'].append(walk(q,fitted,point=True)[-1].v)
            if direct is not None and len(path)>=2:
                u = uv[-1,0]
                for key,ratio in [('v_zero',0.),('v_half',.5),('v_full',1.)]:
                    last = banks[-1].fuse(u,u*ratio)
                    draws[key].append(last.step(path[-2],len(path)-1).v)
                if len(path)==2:
                    group = p.group[te] if p.name in TRAIN else np.zeros(len(te))
                    moved = exchange(q,group,p.who[te])
                    last = fitted[-1]
                    draws['swap_h_blind'].append(last.step(path[0]._replace(h=moved),1).v)
                    draws['zero_history'].append(last.step(path[0]._replace(h=np.zeros_like(q)),1).v)
    # Only a separate, measured-input forecast uses the held cut.
    if ablate and len(banks)==2 and direct is not None:
        observed = initial(p.x[te,cols[1]]-mu[1])
        for uv,local in zip(record['full'],preserved):
            edge = banks[-1].fuse(*uv[-1])
            draws['refresh'].append(edge.step(observed._replace(h=q),1).v)
            draws['swap_history'].append(edge.step(observed._replace(h=moved),1).v)
            draws['reset'].append(local.step(observed,1).v)
    out = {k:np.mean(v,0) for k,v in draws.items()}
    trajectory = np.stack(traces,1)
    np.testing.assert_allclose(np.mean(trajectory[:,:,-1,0],1),out['memory'],atol=1e-12)
    return out,mu,trajectory,dict(record)


def case(src,baseline,p,folders,weights,small,nets):
    cfgs = json.loads(src.with_suffix('.json').read_text())
    with np.load(src) as z:
        meta = {k:z[k] for k in ('task','unit','group','row')}
        if small:
            reader,center = z['reader'],z['held_mean']
    stores = [defaultdict(list) for _ in folders]
    decisions = []
    for j,cfg in enumerate(cfgs):
        te = meta['row'][meta['task']==j]
        out,mu,trace,record = predict(p,cfg,te,nets)
        decisions.append(record)
        stores[0]['trajectory'].append(trace)
        for i,d in enumerate(stores):
            loc = center[j] if i else mu
            for k,v in out.items():
                d['y_'+k].append((v@reader[j] if i else v)+loc[-1])
            v = trace[:,:,0,0].mean(1)
            d['mid'].append((v@reader[j] if i else v)+loc[1])
    write(weights/src.with_suffix('.json').name,decisions)
    for d,h,dest in zip(stores,baseline,folders):
        result = {k:np.concatenate(v) for k,v in d.items()}
        with np.load(h) as z:
            for key,value in meta.items():
                np.testing.assert_array_equal(value,z[key])
            result.update(**meta,target=z['target'],truth_mid=z['truth_mid'],base_mid=z['mid'])
            for k in ('memory','local','direct','half','return','H','H_direct','H_local','G','B','stage',
                      'persist','tuned_path','tuned_direct','decay','linear','point','direct_8','direct_65',
                      'direct_latent','shared_ridge'):
                if 'y_'+k in z:
                    label = {'memory':'I','local':'I_local','direct':'I_direct','point':'H_point'}.get(k,k)
                    result['y_'+label] = z['y_'+k]
        np.savez(dest/src.name,**result)
    print(src,flush=True)


def run(role):
    torch.set_num_threads(1)
    root = Path('studies')
    fresh = role in ('new','clock')
    for small in ([False] if role=='clock' else [False,True]):
        axes = ['l','h'] if small else ['']
        first = axes[0]
        origin = root/(role+first if fresh else 'g'+first+role)
        prior = [root/('i'+code+role) for code in axes]
        for d in [origin,*prior]:
            verify(d)
        dest = [root/('j'+code+role) for code in axes]
        weights = Path('pooled_gates')/dest[0].name
        for d in [weights,*dest]:
            d.mkdir(parents=True,exist_ok=False)
        for path in sorted(origin.glob('*.npz')):
            name,j,_ = path.stem.split('-')
            panel = data(name,int(j),small,fresh)
            case(path,[k/path.name for k in prior],panel,dest,weights,small,models(name,fresh))
        seal(weights)
        for d in dest:
            seal(d)
            score(d,d.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('role',choices=['dev','test','transfer','new','clock'])
    run(ap.parse_args().role)
