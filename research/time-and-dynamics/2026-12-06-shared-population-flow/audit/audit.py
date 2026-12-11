"""Frozen low-capacity population controls. Usage: python audit.py edges.npz genes.tsv out/"""
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


LEVELS = (np.arange(32) + 0.5) / 32
NAMES = ['carry', 'schedule', 'shared_velocity', 'shared_affine', 'schedule_affine',
         'schedule_kernel', 'direct_ridge', 'direct_kernel', 'skip', 'swap', 'restart']


def center_kernel(k, train_mean, grand):
    return k - k.mean(1, keepdims=True) - train_mean + grand


class Fit:
    def __init__(self, x, y, h, mode):
        self.mode = mode
        self.base = y.mean(0)
        self.velocity = ((y - x) / h[:, None]).mean(0)
        self.center = x.mean(0)
        self.scale = np.maximum(x.std(0), .03)
        vel = mode == 'shared_affine'
        self.inputs = np.c_[(x-self.center)/self.scale, np.log(h)] if vel else (x-self.center)/self.scale
        self.delta = mode in ('shared_affine',)
        target = (y - x) / h[:, None] if self.delta else y
        self.offset = target.mean(0)
        k = self.kernel(self.inputs)
        self.kmean = k.mean(0)
        self.grand = k.mean()
        self.weight = np.linalg.solve(center_kernel(k, self.kmean, self.grand) + np.eye(len(k)), target-self.offset)

    def kernel(self, x):
        if 'kernel' in self.mode:
            return np.exp(-np.square(x[:, None] - self.inputs).mean(-1)/2)
        return x @ self.inputs.T / self.inputs.shape[1]

    def __call__(self, x, h):
        if self.mode == 'carry':
            return x
        if self.mode == 'shared_velocity':
            return np.sort(x + h[:, None]*self.velocity, axis=1)
        if self.mode == 'schedule':
            return np.repeat(self.base[None], len(x), 0)
        z = (x-self.center)/self.scale
        if self.delta:
            z = np.c_[z, np.log(h)]
        p = center_kernel(self.kernel(z), self.kmean, self.grand) @ self.weight + self.offset
        y = x + h[:, None]*p if self.delta else p
        return np.sort(y, axis=1)


def controls(x, y, n):
    # Distinct quantile couplings of the exact same two empirical endpoint marginals.
    c = x-x.mean()
    d = (y-x) - (y-x).mean()
    if c @ c > 1e-18:
        d -= c * (c @ d)/(c @ c)
    z = c+d/n
    # Tangent projection preserves variance at first order only. Scalar retraction is exact.
    v = np.mean(c*c)
    ref = z * (np.sqrt(v/np.mean(z*z)) if np.mean(z*z)>1e-18 else 0)
    return [float(abs(((x+y)/2).var()-((x+y[::-1])/2).var())),
            float(abs(z.var()-v)), float(abs(z.var()-v-d.var()/n**2)), float(abs(ref.var()-v))]


def gene_views(features, observed, symbol_map, train):
    symbols = [symbol_map.get(k, '') for k in features]
    ribo = np.array([bool(re.fullmatch(r'RP[SL](?:\d+[A-Z]?|P[012])', s)) for s in symbols]) & observed
    idx = np.flatnonzero(ribo)
    if not len(idx):
        raise ValueError('ribosomal genes missing from measured panel')
    # Same size and nearest expression mean/SD on training cells. One fixed control per study.
    stats = np.stack((train.mean(0), train.std(0)), axis=1).astype(float)
    stats /= np.maximum(stats[observed].std(0), 1e-8)
    pool = list(np.flatnonzero(observed & ~ribo))
    matched = []
    for k in np.random.default_rng(579).permutation(idx):
        dist = np.square(stats[pool] - stats[k]).sum(1)
        closest = np.argsort(dist, kind='stable')[:5]
        loc = int(np.random.default_rng(579+int(k)).choice(closest))
        matched.append(pool.pop(loc))
    return {'ribosomal':idx, 'matched':np.array(matched)}


def run(data, genes, output):
    output.mkdir(parents=True, exist_ok=True)
    with genes.open(encoding='utf-8-sig') as f:
        smap = {r['gene_id']:r['gene_symbol'] for r in csv.DictReader(f, delimiter='\t')}
    with np.load(data, allow_pickle=False) as archive:
        a = {s:archive[s] for s in ('source_x','target_x','source_valid','target_valid','source_observed','target_observed','source_id','target_id','background_id','trajectory_id','group_id','source_time_hours','elapsed_hours','split','feature_names','source_canonical_donor_id')}
    for key in ('trajectory_id','source_canonical_donor_id','group_id'):
        for unit in np.unique(a[key]):
            assert len(np.unique(a['split'][a[key]==unit]))==1
    rows = []
    directions = {}
    predictions = {}
    for study in sorted(set(a['background_id'])):
        ids = np.where(a['background_id']==study)[0]
        pop = {}
        path = defaultdict(list)
        for i in ids:
            path[str(a['trajectory_id'][i])].append(i)
            for side in ('source', 'target'):
                label = str(a[side+'_id'][i])
                if label not in pop:
                    pop[label]=a[side+'_x'][i][a[side+'_valid'][i]]
        train_ids = ids[a['split'][ids]=='train']
        train_pops = sorted(set(a['source_id'][train_ids])|set(a['target_id'][train_ids]))
        measured = a['source_observed'][ids[0]]
        assert (a['source_observed'][ids]==measured).all() and (a['target_observed'][ids]==measured).all()
        views = gene_views(a['feature_names'], measured, smap, np.concatenate([pop[k] for k in train_pops]))
        for name, indices in views.items():
            directions[study+'/'+name] = [smap[k] for k in a['feature_names'][indices]]
            q = {p:np.quantile(v[:,indices].mean(1), LEVELS) for p,v in pop.items()}
            x = np.stack([q[str(a['source_id'][i])] for i in ids])
            y = np.stack([q[str(a['target_id'][i])] for i in ids])
            idx = {v:j for j,v in enumerate(ids)}
            schedules = defaultdict(lambda: defaultdict(list))
            for trajectory, es in path.items():
                es.sort(key=lambda i:a['source_time_hours'][i])
                for i,j in zip(es, es[1:]):
                    assert a['target_id'][i] == a['source_id'][j]
                    schedules[tuple([a['source_time_hours'][i],a['elapsed_hours'][i],a['elapsed_hours'][j]])][str(a['split'][i])].append((idx[i],idx[j]))
            t = a['source_time_hours'][ids]
            h = a['elapsed_hours'][ids]/24
            train = a['split'][ids]=='train'
            shared = {m:Fit(x[train],y[train],h[train],m) for m in ('carry','shared_velocity','shared_affine')}
            for schedule,splits in sorted(schedules.items()):
                if not all(splits.get(k) for k in ('train','val','test')):
                    continue
                a0,a1,a2 = schedule
                i0 = train & (t==a0) & (h==a1/24)
                i1 = train & (t==a0+a1) & (h==a2/24)
                ti,tj = np.array(splits['train']).T
                start={m:Fit(x[i0],y[i0],h[i0],m) for m in ('schedule','schedule_affine','schedule_kernel')}
                end={m:Fit(x[i1],y[i1],h[i1],m) for m in start}
                direct={m:Fit(x[ti],y[tj],h[ti]+h[tj],m) for m in ('direct_ridge','direct_kernel')}
                for role in ('val','test'):
                    ii,jj = np.array(splits[role]).T
                    swap = np.roll(np.arange(len(ii)),1)
                    for m in NAMES:
                        if m in shared:
                            mid=shared[m](x[ii],h[ii]); pred=shared[m](mid,h[jj])
                        elif m in direct:
                            pred=direct[m](x[ii],h[ii]+h[jj])
                        else:
                            base=m if m in start else 'schedule_affine'
                            mid=start[base](x[ii],h[ii])
                            if m=='skip':
                                mid=x[ii]+(y[i0]-x[i0]).mean(0)
                            if m=='swap':
                                mid=x[ii]+(mid-x[ii])[swap]
                            if m=='restart':
                                mid=y[ii]
                            pred=end[base](mid,h[jj])
                        predictions[f'{study}_{name}_{role}_{int(a0)}_{int(a1)}_{int(a2)}_{m}']=pred
                        for k,i in enumerate(ii):
                            obs=y[jj[k]]
                            rows.append([36+NAMES.index(m),study,name,role,str(a['group_id'][ids[i]]),str(a['trajectory_id'][ids[i]]),a0,float(np.square(pred[k]-obs).mean()), abs(pred[k].mean()-obs.mean()),abs(pred[k].std()-obs.std())])
                    for k,i in enumerate(ii):
                        diagnostic=controls(x[i],y[i],1)
                        diagnostic4=controls(x[i],y[i],4)
                        first=shared['shared_affine'](x[[i]],h[[i]])
                        composed=shared['shared_affine'](first,h[[jj[k]]])
                        semigroup=shared['shared_affine'](x[[i]],h[[i]]+h[[jj[k]]])-composed
                        for r,values in [(47,[diagnostic[0],None,None]),(48,[diagnostic[1],diagnostic4[1],diagnostic4[2]]),(49,[diagnostic[3],None,None]),(50,[float(np.square(semigroup).mean()),None,None])]:
                            rows.append([r,study,name,role,str(a['group_id'][ids[i]]),str(a['trajectory_id'][ids[i]]),a0,*values])
    with (output/'rows.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['round','study','projection','split','group','trajectory','start_hours','primary','secondary','tertiary']); w.writerows(rows)
    np.savez_compressed(output/'predictions.npz',**predictions)
    summary=[]
    for key in sorted(set(tuple(r[:4]) for r in rows)):
        subset=[r for r in rows if tuple(r[:4])==key]
        groups=sorted(set(r[4] for r in subset))
        scores = {g:float(np.mean([r[7] for r in subset if r[4]==g])) for g in groups}
        summary.append(dict(zip(['round','study','projection','split'],key),mean=float(np.mean(list(scores.values()))),groups=scores,windows=len(subset)))
    (output/'summary.json').write_text(json.dumps({'directions':directions,'entries':summary,'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest()},indent=1))


if __name__ == '__main__':
    run(*(Path(arg) for arg in sys.argv[1:]))

