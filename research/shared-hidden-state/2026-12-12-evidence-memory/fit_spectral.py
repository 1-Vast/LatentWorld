"""Fit F's identifiable two-step coupling on source training populations alone."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from panels import load, split_support
from retention import scale
from score import aggregate
from sources import TRAIN, write
from spectral import SpectralEdge, least_squares, path
from training import episodes


def normalize(p,cols,sets):
    rows = [sets[0]]+[np.union1d(i,j) for i,j in zip(sets,sets[1:])]+[sets[-1]]
    panels = [p.x[t,c] for t,c in zip(rows,cols)]
    mu = np.stack([x.mean(0) for x in panels])
    scales = np.array([scale(x) for x in panels])
    return mu,scales


def fit_edges(p,cols,sets,scales,penalty,kind):
    return [SpectralEdge(p.x[t,a]/scales[j],p.x[t,b]/scales[j+1],penalty,kind)
            for j,(a,b,t) in enumerate(zip(cols,cols[1:],sets))]


def fit(kind,penalty):
    all_moments,counts = [],{}
    for name in TRAIN:
        p = load(name)[0]
        blocks = defaultdict(list)
        for cols,te,tr,group in episodes(p):
            assert not set(group[te]) & set(group[tr])
            choices = [[tr,tr]]
            left,right = split_support(p,tr)
            if min(len(left),len(right))>=2:
                choices.extend([[left,right],[right,left]])
            for sets in choices:
                mu,sigma = normalize(p,cols,sets)
                q = (p.x[te][:,cols]-mu)/sigma[:,None]
                edges = fit_edges(p,cols,sets,sigma,penalty,kind)
                base,full = [path(q[:,0],edges,a)[-1][0] for a in (0.,1.)]
                extra = full-base
                norm = max(1.e-12,np.mean(q[:,2]**2))
                m = np.array([np.mean(extra*(q[:,2]-base)),np.mean(extra**2)])/norm
                blocks[group[te[0]]].append(m)
        counts[name] = [len(blocks),sum(map(len,blocks.values()))]
        all_moments.append(np.mean([np.mean(v,0) for v in blocks.values()],0))
    return least_squares(all_moments),counts


def validate(kind,penalty,alpha):
    ratios = {}
    for name in TRAIN:
        p = load(name)[0]
        for variant in ('paired','disjoint'):
            key = name+'-0-'+variant
            file = Path('arrays/dev')/key
            cfgs = json.loads(file.with_suffix('.json').read_text())
            with np.load(file.with_suffix('.npz')) as z:
                groups,units,tasks,rows = (z[k] for k in ['group','unit','task','row'])
                errors = np.empty((len(groups),2))
            for j,cfg in enumerate(cfgs):
                use = tasks==j
                te = rows[use]
                cols,sets = cfg['cols'],[np.asarray(t) for t in cfg['supports']]
                mu,sigma = normalize(p,cols,sets)
                q = (p.x[te][:,cols]-mu)/sigma[:,None]
                edges = fit_edges(p,cols,sets,sigma,penalty,kind)
                est = path(q[:,0],edges,alpha)[-1][0]
                errors[use] = sigma[-1]**2*np.stack([np.mean((est-q[:,2])**2,1),np.mean(q[:,2]**2,1)],1)
            joint = aggregate(groups,units,errors)[1].mean(0)
            ratios[key] = float(np.sqrt(joint[0]/joint[1]))
    return ratios


if __name__=='__main__':
    table,lock = {},{}
    for kind in ('split','rbf'):
        results = []
        for penalty in (.25,1.,4.,16.):
            alpha,counts = fit(kind,penalty)
            ratios = validate(kind,penalty,alpha)
            score = float(np.mean(list(ratios.values())))
            results.append(dict(penalty=penalty,alpha=alpha,ratios=ratios,score=score))
            print(kind,penalty,alpha,score,flush=True)
        table[kind] = results
        lock[kind] = min(results,key=lambda r:r['score'])
    write('evidence/spectral.json',dict(train_blocks_and_episodes=counts,grid=table,lock=lock))
