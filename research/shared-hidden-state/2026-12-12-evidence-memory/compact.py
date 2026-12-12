"""Run all fixed neural weights in one shared 65 -> 8 frame. Evaluate 51 other genes."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from evaluate_bound import bounded_step
from evaluate_context import context_step
from fit_bounded import read
from forecast import context, exchange, net_coefficients, propagate
from panels import load
from sources import TRAIN, EXTERNAL, GEOMETRY, INPUTS, sha, write
from training import read_models


def projection():
    with np.load(GEOMETRY,allow_pickle=False) as g:
        genes, enc, dec, cov = (g[k] for k in ('genes','encoder_cols','score_cols','cov'))
    common = set(genes)
    for path in INPUTS.values():
        with np.load(path,allow_pickle=False) as rows:
            common.intersection_update(rows['genes'])
    enter = np.isin(genes[enc],list(common))
    score = np.isin(genes[dec],list(common))
    assert (len(common),enter.sum(),score.sum()) == (684,65,51)
    eig, vec = np.linalg.eigh(cov[np.ix_(enter,enter)])
    basis = vec[:, -8:][:,::-1].copy()
    basis *= np.sign(basis[np.abs(basis).argmax(0),np.arange(8)])
    np.testing.assert_allclose(basis.T@basis,np.eye(8),atol=1e-12)
    assert not set(genes[enc][enter]) & set(genes[dec][score])
    return genes[enc][enter],genes[dec][score],basis


def ridge(x,y):
    x,y = x.reshape(-1,x.shape[-1]),y.reshape(-1,y.shape[-1])
    g = x.T@x
    return np.linalg.solve(g+max(.1*g.trace()/len(g),1.e-12)*np.eye(len(g)),x.T@y)


def exponential(z,hours):
    # Time units cancel after rescaling the nonnegative rate.
    t = hours/np.mean(hours)
    r = []
    for u in range(z.shape[-1]):
        def fit(k):
            return np.mean((z[:,:2,u]*np.exp(-k*t)-z[:,1:,u])**2)
        result = minimize_scalar(fit,bounds=(0,16),method='bounded')
        assert result.success
        r.append(min((0.,result.x,16.),key=fit))
    return np.exp(-np.asarray(r)*t.sum())


def controls(tr, te, x, y, z, dt):
    q = z[te,0]
    a = z[tr]
    step = ridge(a[:,:2],a[:,1:])
    latent = dict(stage=np.zeros_like(q), persist=q, decay=q*exponential(a,dt),
                  shared_ridge=q@step@step, direct_latent=q@ridge(a[:,0],a[:,2]),
                  local_ridge=q@ridge(a[:,0],a[:,1])@ridge(a[:,1],a[:,2]))
    score = dict(direct_8=q@ridge(a[:,0],y[tr,2]),
                 direct_65=x[te,0]@ridge(x[tr,0],y[tr,2]),
                 direct_cut=z[te,:2].reshape(len(te),-1)@ridge(a[:,:2].reshape(len(a),-1),y[tr,2]))
    return latent,score


@torch.no_grad()
def run(mode,root,lead):
    torch.set_num_threads(1)
    am,cm = read_models(),read()
    inputs,outputs,basis=projection()
    left, right = root/'latent', root/'held'
    for d in (left,right):
        d.mkdir(exist_ok=False,parents=True)
    np.savez(root/'projection.npz',basis=basis,inputs=inputs,outputs=outputs)
    for name in (EXTERNAL if mode=='transfer' else TRAIN):
        for series,p in enumerate(load(name)):
            ref = {v:i for i,v in enumerate(p.genes)}
            raw = p.x
            u = raw[:,:,[ref[k] for k in inputs]]
            w = raw[:,:,[ref[k] for k in outputs]]
            p.x = u@basis
            p.genes = np.array([str(j) for j in range(8)])
            info,lo,so = defaultdict(list),defaultdict(list),defaultdict(list)
            configs = []
            for fold,cols,tr,te in p.tasks(mode):
                mz, f, _, _ = context(p,cols,[tr,tr])
                z = p.x[:,cols]-mz
                x = u[:,cols]-u[tr][:,cols].mean(0)
                my = w[tr][:,cols].mean(0)
                y = w[:,cols]-my
                reader = ridge(z[tr],y[tr])
                dt = np.diff(p.time[tr][:,cols],axis=1).mean(0)
                cfg = dict(fold=fold,cols=cols.tolist(),supports=[tr.tolist()]*2)
                group = p.group[te] if name in TRAIN else np.zeros(len(te))
                swap = lambda value:exchange(value,group,p.who[te])
                q, mid = z[te,0], z[te,1]
                latent,score = controls(tr,te,x,y,z,dt)
                a = net_coefficients({'memory':am['memory']},f)['memory']
                latent['A'] = np.mean([propagate(q,g,c)[-1][0] for g,c in a],0)
                for code,fn,models in (('B',context_step,am),('C',bounded_step,cm)):
                    pred,path,_=fn(p,cfg,q,mid,f,models,swap)
                    latent[code]=pred['memory']
                    if code==lead:
                        for k in ('memory','refresh','reset','swap_history','skip','swap_state',
                                  'swap_h_blind','direct_edge','folded','wrong_pairs'):
                            latent[k] = pred[k]
                        first = path[:,0,0].mean(1)
                        lo['trajectory'].append(path)
                info['task'].append(np.full(len(te),len(configs)))
                info['group'].append(p.group[te] if name in TRAIN else p.who[te])
                info['unit'].append(p.who[te])
                info['row'].append(te)
                for dest,refmu,obs,hat in ((lo,mz,z,first),(so,my,y,first@reader)):
                    dest['truth_mid'].append(obs[te,1]+refmu[1])
                    dest['base_mid'].append(np.broadcast_to(refmu[1],hat.shape))
                    dest['mid'].append(hat+refmu[1])
                    dest['target'].append(obs[te,2]+refmu[2])
                for k,r in latent.items():
                    lo['y_'+k].append(r+mz[2])
                    score[k]=r@reader
                for k,v in score.items():
                    so['y_'+k].append(v+my[2])
                lo['reader'].append(reader[None])
                lo['latent_mean'].append(mz[None])
                lo['output_mean'].append(my[None])
                configs.append(cfg)
            stem = name+'-'+str(series)+'-paired'
            for out,vals in ((left,lo),(right,so)):
                vals.update(info)
                np.savez(out/(stem+'.npz'),**{k:np.concatenate(v) for k,v in vals.items()})
                write(out/(stem+'.json'),configs)
            print(name,series,len(configs),flush=True)
    for d in (left,right):
        (d/'sealed.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(d.glob('*'))))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['test','val','transfer'])
    ap.add_argument('out',type=Path)
    ap.add_argument('lead',choices=['B','C'])
    args=ap.parse_args()
    run(args.mode,args.out,args.lead)
