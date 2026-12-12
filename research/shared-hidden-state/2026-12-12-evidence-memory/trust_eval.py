"""Transfer of calibrated history on the same query registrations as H and G."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from evaluate_g import seal
from fit_spectral import normalize
from forecast import exchange
from moment_eval import data
from score import main as score,verify
from sources import TRAIN,write
from trust import gains,prepare,rollout
from uncertain import initial


def fit(p,cfg):
    cols = cfg['cols']
    sets = [np.asarray(t) for t in cfg['supports']]
    joined = all(np.array_equal(t,sets[0]) for t in sets)
    if joined:
        paths = [p.x[sets[0]][:,cols]]
        groups = [p.block[sets[0]]]
    else:
        paths = [p.x[t][:,cols[i:i+2]] for i,t in enumerate(sets)]
        groups = [p.block[t] for t in sets]
    mu,_ = normalize(p,cols,sets)
    return mu,prepare(paths,groups)


def predict(p,cfg,te):
    cols = cfg['cols']
    support = np.unique(np.concatenate(cfg['supports']))
    assert not set(p.block[support])&set(p.block[te])
    mu,(banks,risks,direct,fit_info) = fit(p,cfg)
    q = p.x[te,cols[0]]-mu[0]
    path,uv = rollout(q,banks,risks)
    out = {'memory':path[-1].v}
    record = dict(gains=uv,fallback=[r is None for r in risks])
    fitted = [b.fuse(*g) for b,g in zip(banks,uv)]
    if direct is not None:
        # Keep the entire predicted prefix and local coefficient identical.
        u = uv[-1][0]
        for key,ratio in [('v_zero',0.),('v_half',.5),('v_full',1.)]:
            out[key] = banks[-1].fuse(u,u*ratio).step(path[-2],len(path)-1).v
        for mode in ('half','local','return'):
            route,chosen = rollout(q,banks,risks,mode)
            out[mode] = route[-1].v
            record[mode] = chosen
        record['direct'] = gains(fit_info['direct'],'local')
        out['direct'] = direct.fuse(*record['direct']).step(initial(q),0).v
        if len(path)==2:
            cut = path[0]
            out['zero_history'] = fitted[-1].step(cut._replace(h=np.zeros_like(q)),1).v
            group = p.group[te] if p.name in TRAIN else np.zeros(len(te))
            moved = exchange(q,group,p.who[te])
            out['swap_h_blind'] = fitted[-1].step(cut._replace(h=moved),1).v
            # Only this section reads query RNA after the initial state.
            s = initial(p.x[te,cols[1]]-mu[1])
            record['refresh'] = gains(fit_info['observed'])
            observed_edge = banks[1].fuse(*record['refresh'])
            out['refresh'] = observed_edge.step(s._replace(h=q),1).v
            out['swap_history'] = observed_edge.step(s._replace(h=moved),1).v
            out['reset'] = banks[1].fuse(*gains(fit_info['observed'],'local')).step(s,1).v
    return out,mu,np.stack(path).transpose(2,0,1,3),fitted,record


def case(src,baseline,p,folders,weights,small):
    cfgs = json.loads(src.with_suffix('.json').read_text())
    with np.load(src) as z:
        meta = {k:z[k] for k in ('task','unit','group','row')}
        if small:
            reader,center = z['reader'],z['held_mean']
    store = [defaultdict(list) for d in folders]
    matrices,coefficients,n,decisions = [],[],[],[]
    for j,cfg in enumerate(cfgs):
        te = meta['row'][meta['task']==j]
        out,mu,trace,edges,record = predict(p,cfg,te)
        decisions.append(record)
        for b in edges:
            matrices.append(b.weight)
            n.append(len(b.x))
            coefficients.append([b.a,b.b,b.length2,b.noise])
        store[0]['trajectory'].append(trace)
        for i,d in enumerate(store):
            loc = center[j] if i else mu
            for k,v in out.items():
                d['y_'+k].append((v@reader[j] if i else v)+loc[-1])
            v = trace[:,0,0]
            d['mid'].append((v@reader[j] if i else v)+loc[1])
    np.savez(weights/src.name,coef=coefficients,sizes=n,weights=np.concatenate(matrices))
    write(weights/src.with_suffix('.json').name,decisions)
    for d,h,dest in zip(store,baseline,folders):
        result = {k:np.concatenate(v) for k,v in d.items()}
        with np.load(h) as z:
            for key,value in meta.items():
                np.testing.assert_array_equal(value,z[key])
            result.update(**meta,target=z['target'],truth_mid=z['truth_mid'],base_mid=z['mid'])
            for k in ('memory','direct','memoryless','G','B','stage','persist','tuned_path','tuned_direct',
                      'decay','linear','point','direct_8','direct_65','direct_latent','shared_ridge'):
                if 'y_'+k not in z:
                    continue
                label = {'memory':'H','direct':'H_direct','memoryless':'H_local'}.get(k,k)
                result['y_'+label] = z['y_'+k]
        np.savez(dest/src.name,**result)
    print(src,flush=True)


def run(role):
    root = Path('studies')
    fresh = role in ('new','clock')
    for small in ([False] if role=='clock' else [False,True]):
        axes = ['l','h'] if small else ['']
        first = axes[0]
        origin = root/(role+first if fresh else 'g'+first+role)
        prior = [root/('u'+code+role) for code in axes]
        for d in [origin,*prior]:
            verify(d)
        dest = [root/('i'+code+role) for code in axes]
        weights = Path('trust_fits')/dest[0].name
        for d in [weights,*dest]:
            d.mkdir(parents=True,exist_ok=False)
        for path in sorted(origin.glob('*.npz')):
            name,j,_ = path.stem.split('-')
            panel = data(name,int(j),small,fresh)
            case(path,[k/path.name for k in prior],panel,dest,weights,small)
        seal(weights)
        for d in dest:
            seal(d)
            score(d,d.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('role',choices=['dev','test','transfer','new','clock'])
    run(ap.parse_args().role)
