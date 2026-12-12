"""Replay G on the original task registry, including longer compact readouts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import torch

from compact import ridge,projection
from family_tasks import family
from forecast_g import load_fit,predict
from panels import load
from score import verify
from sources import sha,write


def latent_controls(z,times,q):
    def decay(a):
        def loss(k):
            return np.mean((np.exp(-times*k)*a[:,:-1]-a[:,1:])**2)
        fit = minimize_scalar(loss,bounds=(0,16),method='bounded')
        assert fit.success
        return min((0.,fit.x,16.),key=loss)
    times = times/np.mean(times)
    rate = np.array([decay(t) for t in z.transpose(2,0,1)])
    shared = ridge(z[:,:-1],z[:,1:])
    a,b = q,q
    for j in range(1,z.shape[1]):
        a = a@shared
        b = b@ridge(z[:,j-1],z[:,j])
    return dict(stage=0*q,persist=q,local_ridge=b,shared_ridge=a,decay=q*np.exp(-rate*times.sum()),
                direct_latent=q@ridge(z[:,0],z[:,-1]))


def compact_task(p,cfg,te,u,w,ref):
    cols = cfg['cols']
    tr = np.asarray(cfg['supports'][0])
    z = p.x[:,cols]-ref
    x = u[:,cols]-u[tr][:,cols].mean(0)
    means = w[tr][:,cols].mean(0)
    y = w[:,cols]-means
    reader = ridge(z[tr],y[tr])
    dt = np.diff(p.time[tr][:,cols],axis=1).mean(0)
    controls = latent_controls(z[tr],dt,z[te,0])
    held = dict(direct_8=z[te,0]@ridge(z[tr,0],y[tr,-1]),
                direct_65=x[te,0]@ridge(x[tr,0],y[tr,-1]))
    return controls,reader,means,held


def add_previous(src,small,tag,stem):
    code = ('l' if tag.startswith('l') else 'h') if small else ''
    role = tag[1:] if small else tag
    file = Path('studies')/('f'+code+role)/(stem+'.npz')
    if not file.exists():
        assert small and not stem.endswith('paired')
        return
    with np.load(file) as z:
        for field in ['task','unit','row','target']:
            np.testing.assert_allclose(src[field],z[field],atol=1e-12) if field=='target' else np.testing.assert_array_equal(src[field],z[field])
        for name in ('A','B','C','D','E','tuned_path','tuned_direct','feature_direct','stage','persist','decay'):
            key = 'y_'+name
            if key in z:
                if key in src:
                    np.testing.assert_allclose(src[key],z[key],atol=1e-9)
                else:
                    src[key] = z[key]
        src['y_F'] = z['y_memory']
        src['y_F_half'] = z['y_half']


def save_case(p,cfgs,info,stem,models,folders,small,tag,frame=None,old=True):
    """Each task supplies training indices and a fixed row registry for evaluation."""
    if small:
        inputs,outputs,basis = frame
        axis = {k:i for i,k in enumerate(p.genes)}
        u = p.x[:,:,[axis[k] for k in inputs]]
        w = p.x[:,:,[axis[k] for k in outputs]]
        p.x = u@basis
    stores,metadata = [defaultdict(list) for _ in folders],[]
    for j,cfg in enumerate(cfgs):
        te = info['row'][info['task']==j]
        pred,traj,mu,extra = predict(p,cfg,te,models)
        cols = cfg['cols']
        mid = traj[:,0,0].mean(1)*extra['scales'][1]
        np.testing.assert_allclose(pred['memory'],traj[:,-1,0].mean(1)*extra['scales'][-1],atol=1e-12)
        stores[0]['trajectory'].append(traj)
        stores[0]['reference'].append(mu[None])
        if small:
            controls,reader,my,held = compact_task(p,cfg,te,u,w,mu)
            pred.update(controls)
            stores[0]['reader'].append(reader[None])
            stores[0]['held_mean'].append(my[None])
            for k,v in held.items():
                stores[1]['y_'+k].append(v+my[-1])
        elif 'controls' in info:
            pred.update(info['controls'](p,cfg,te,mu))
        metadata.append(dict(**cfg,**extra))
        for i,out in enumerate(stores):
            ref = my if i else mu
            obs = w if i else p.x
            out['truth_mid'].append(obs[te,cols[1]])
            out['target'].append(obs[te,cols[-1]])
            out['mid'].append((mid@reader if i else mid)+ref[1])
            out['base_mid'].append(np.broadcast_to(ref[1],out['mid'][-1].shape))
            for name,value in pred.items():
                if not name.startswith('swap'):
                    assert np.isfinite(value).all(),name
                prefix = 'obs_' if name=='conditional' else 'y_'
                out[prefix+name].append((value@reader if i else value)+ref[-1])
    for i,(folder,out) in enumerate(zip(folders,stores)):
        src = {k:np.concatenate(v) for k,v in out.items()}
        src.update({k:info[k] for k in ('task','row','group','unit')})
        if old:
            add_previous(src,small,('lh'[i] if small else '')+tag,stem)
        np.savez(folder/(stem+'.npz'),**src)
        write(folder/(stem+'.json'),metadata)
    print(stem,'compressed' if small else 'wide',len(cfgs),flush=True)


def seal(folder):
    (folder/'sealed.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(folder.glob('*'))))


def evaluate(tag):
    torch.set_num_threads(1)
    base = Path('arrays')/tag
    verify(base)
    dirs = [Path('studies')/('g'+code+tag) for code in ('','l','h')]
    for d in dirs:
        d.mkdir(exist_ok=False,parents=True)
    frame = projection()
    nets = {}
    for path in sorted(base.glob('*.npz')):
        name,series,variant = path.stem.split('-')
        excluded = family(name)
        if excluded not in nets:
            nets[excluded] = load_fit(excluded)
        cfgs = json.loads(path.with_suffix('.json').read_text())
        with np.load(path) as inputs:
            info = {k:inputs[k] for k in ('unit','group','task','row')}
        p = load(name)[int(series)]
        save_case(p,cfgs,info,path.stem,nets[excluded],dirs[:1],False,tag)
        if variant!='disjoint':
            save_case(p,cfgs,info,path.stem,nets[excluded],dirs[1:],True,tag,frame)
    for d in dirs:
        seal(d)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag',choices=['dev','test','transfer'])
    evaluate(ap.parse_args().tag)
