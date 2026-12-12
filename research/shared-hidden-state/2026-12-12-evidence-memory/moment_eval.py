"""Matched H estimates on G's sealed task registry. Study-level results only in evidence/."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from compact import projection
from evaluate_g import seal
from fit_spectral import normalize
from forecast import exchange
from panels import load
from score import aggregate, main as score, put, verify
from sources import TRAIN
from uncertain import Edge, initial


def walk(q,edges,*,point=False,lag=False,clear=False):
    s = initial(q)
    trace = []
    for j,e in enumerate(edges):
        if clear:
            zero = np.zeros_like(q)
            s = s._replace(h=zero,c=zero,r=zero)
        s = e.step(s,j,point=point,lag=lag)
        assert all(np.isfinite(t).all() for t in s)
        assert (s.p>0).all() and (s.p*s.r-s.c**2>=-1.e-10).all()
        trace.append(s)
    return trace


def blind(q,pairs,joined):
    def fit(variant):
        result = []
        for j,(x,y) in enumerate(pairs):
            hist = None
            if joined and j and variant!='memoryless':
                hist = pairs[j-1][0] if variant=='lag' else np.mean([t[0] for t in pairs[:j]],0)
            result.append(Edge(x,y,hist,pooled=variant=='pooled',kernel=variant!='linear'))
        return result
    full = fit('memory')
    path = walk(q,full)
    states = dict(memory=path[-1],point=walk(q,full,point=True)[-1])
    for key in ('linear','pooled'):
        states[key] = walk(q,fit(key))[-1]
    if joined:
        states['history_off'] = walk(q,full,clear=True)[-1]
        plain = fit('memoryless')
        states['memoryless'] = walk(q,plain)[-1]
        states['lag'] = walk(q,fit('lag'),lag=True)[-1]
        states['direct'] = Edge(pairs[0][0],pairs[-1][1]).step(initial(q),0)
        if len(pairs)==2:
            for field in ('v','p'):
                np.testing.assert_allclose(getattr(states['memory'],field),
                                           getattr(states['lag'],field),atol=1e-11)
    else:
        plain = full
    return states,path,full,plain


def predict(p,cfg,te):
    cols,sets = cfg['cols'],[np.asarray(s) for s in cfg['supports']]
    blocks = p.block
    assert not set(blocks[te])&set(blocks[np.concatenate(sets)])
    joined = all(np.array_equal(t,sets[0]) for t in sets)
    mu,_ = normalize(p,cols,sets)
    q = p.x[te,cols[0]]-mu[0]
    pairs = []
    for i,tr in enumerate(sets):
        x,y = p.x[tr,cols[i]],p.x[tr,cols[i+1]]
        pairs.append((x-x.mean(0),y-y.mean(0)))
    states,path,edges,plain = blind(q,pairs,joined)
    result = {k:s.v for k,s in states.items()}
    variances = {k:s.p for k,s in states.items() if k in ('memory','point','memoryless','linear','direct')}
    # Only the separate measured restart can use true query RNA at the cut.
    if len(sets)==2:
        groups = p.group[te] if p.name in TRAIN else np.zeros(len(te))
        moved = exchange(path[0].h,groups,p.who[te])
        obs = initial(p.x[te,cols[1]]-mu[1])
        result['refresh'] = edges[1].step(obs._replace(h=q),1).v
        result['reset'] = plain[1].step(obs,0).v
        if joined:
            result['swap_history'] = edges[1].step(obs._replace(h=moved),1).v
            result['swap_h_blind'] = edges[1].step(path[0]._replace(h=moved),1).v
    trace = np.stack(path).transpose(2,0,1,3)
    return result,variances,trace,mu,edges


def data(name,j,small,fresh):
    if fresh:
        from holdout import panels
        p = list(panels(name,all_features=small))[j]
    else:
        p = load(name)[j]
    if small:
        inputs,_,basis = projection()
        axis = {k:i for i,k in enumerate(p.genes)}
        p.x = p.x[:,:,[axis[k] for k in inputs]]@basis
    return p


def scores(pred,truth,var):
    err = pred-truth
    s = np.sqrt(var)
    z = err/s
    nll = .5*(np.log(2*np.pi*var)+z*z)
    crps = s*(z*(2*ndtr(z)-1)+np.sqrt(2/np.pi)*np.exp(-.5*z*z)-1/np.sqrt(np.pi))
    return np.stack([v.mean(1) for v in (nll,crps,abs(z)<=1.6448536269514722,s)],1)


def case(base,held,p,folders,weights,diagnostics):
    cfgs = json.loads(base.with_suffix('.json').read_text())
    name,j,condition = base.stem.split('-')
    with np.load(base) as z:
        info = {k:z[k] for k in ('row','task','unit','group')}
        if held is not None:
            reader,means = z['reader'],z['held_mean']
    stores = [defaultdict(list) for _ in folders]
    params,sizes,values = [],[],[]
    for k,cfg in enumerate(cfgs):
        te = info['row'][info['task']==k]
        out,var,trace,mu,edges = predict(p,cfg,te)
        cols = cfg['cols']
        stores[0]['trajectory'].append(trace)
        for e in edges:
            params.append([e.a,e.b,e.noise,e.length2])
            sizes.append(len(e.weight))
            values.append(e.weight)
        for label,w in var.items():
            stores[0]['variance_'+label].append(w)
            stats = scores(out[label]+mu[-1],p.x[te,cols[-1]],w)
            take = info['task']==k
            diagnostics[name,condition,label].append((info['unit'][take],info['group'][take],stats))
        for i,store in enumerate(stores):
            offset = means[k] if i else mu
            for label,v in out.items():
                store['y_'+label].append((v@reader[k] if i else v)+offset[-1])
            mid = trace[:,0,0]
            store['mid'].append((mid@reader[k] if i else mid)+offset[1])
        np.testing.assert_allclose(trace[:,-1,0],out['memory'],atol=1e-12)
    np.savez(weights/base.name,params=np.asarray(params),sizes=sizes,weights=np.concatenate(values))
    for old,folder,store in zip([base,held],folders,stores):
        src = {k:np.concatenate(v) for k,v in store.items()}
        with np.load(old) as z:
            for k,v in info.items():
                np.testing.assert_array_equal(v,z[k])
            src.update(**info,target=z['target'],truth_mid=z['truth_mid'],base_mid=z['mid'],y_G=z['y_memory'])
            for key in ('B','C','D','E','F','tuned_path','tuned_direct','stage','persist',
                        'local_ridge','shared_ridge','direct_65','direct_8','decay','direct_latent'):
                if 'y_'+key in z:
                    src['y_'+key] = z['y_'+key]
        np.savez(folder/base.name,**src)
    print(base,flush=True)


def run(role):
    root = Path('studies')
    fresh = role in ('new','clock')
    for small in ([False] if role=='clock' else [False,True]):
        def old(code):
            return root/(role+code if fresh else 'g'+code+role)
        base = old('l' if small else '')
        verify(base)
        if small:
            verify(old('h'))
        tags = ['u'+k+role for k in (('l','h') if small else ('',))]
        dirs = [root/tag for tag in tags]
        weights = Path('moment_fits')/tags[0]
        for folder in dirs+[weights]:
            folder.mkdir(exist_ok=False,parents=True)
        diagnostics = defaultdict(list)
        for path in sorted(base.glob('*.npz')):
            name,j,_ = path.stem.split('-')
            p = data(name,int(j),small,fresh)
            case(path,old('h')/path.name if small else None,p,dirs,weights,diagnostics)
        seal(weights)
        for tag,d in zip(tags,dirs):
            seal(d)
            score(d,tag)
        rows = []
        for (name,condition,label),raw in sorted(diagnostics.items()):
            unit,groups,stats = [np.concatenate(v) for v in zip(*raw)]
            value = aggregate(groups,unit,stats)[1].mean(0)
            rows.append(dict(study=name,condition=condition,method=label,nll=value[0],crps=value[1],
                             coverage90=value[2],scale=value[3]))
        put(Path('evidence')/(tags[0]+'_distribution.csv'),rows)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('role',choices=['dev','test','transfer','new','clock'])
    run(ap.parse_args().role)
