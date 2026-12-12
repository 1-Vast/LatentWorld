"""Post hoc sensitivity of sealed main scores. No fitting, prediction or gate changes."""
import csv
from itertools import product
from pathlib import Path

import numpy as np


# Three permanent stay wells, permanent 15/17/18, day-1 extra, day-2/3 crossover.
LAYOUT = {1.: (45,46,47,42,43,44,41,48),
          3.164: (26,27,28,31,30,29,32,25),
          10.: (21,22,23,18,19,20,17,24)}
ARMS = ('stay','15','17','18')
OTHER = (0,1,3)
METHODS = ('T','D','Sum','O')
GRID = (0.,.25,.5,1.,2.)
TOL = 1.e-8


def contrasts(z):
    return z[2]-z[list(OTHER)]


def rankings(day,dose,y,scale):
    for start,label in ((0,'all'),(1,'switch')):
        delta = y[start:]-y[start:].min()
        gap = np.sort(delta)[1]
        for mult in GRID:
            radius = mult*scale
            possible = [a for a,g in zip(ARMS[start:],delta) if g<=2*radius+TOL]
            yield dict(day=day,dose=dose,menu=label,multiplier=mult,radius=radius,
                       first_tie_radius=max(0.,gap-TOL)/2,
                       possible_best='|'.join(possible),unique=int(len(possible)==1))


def bounds(error,design,scales):
    """Exact common disturbance per well ID. Axes are dose, day, contrast, corner."""
    corners = np.array(list(product((-1.,1.),repeat=8))).T
    unit = (design @ corners)*scales[:,None,None,None]
    for mult in GRID:
        loss = {k:(e[...,None]+mult*unit)**2 for k,e in error.items()}
        for base in METHODS[1:]:
            for ratio in (1.,.95):
                # Concave in the SAME disturbance for T and its comparator.
                gap = ratio**2*loss[base]-loss['T']
                fixed = gap.mean(axis=(1,2)).min(axis=-1).mean()
                daily = gap.mean(axis=2).min(axis=-1).mean(axis=0)
                assert daily.mean()<=fixed+1.e-10
                yield dict(comparator=base,ratio=ratio,multiplier=mult,
                           rmse_T=np.sqrt(np.mean(error['T']**2)),
                           rmse_base=np.sqrt(np.mean(error[base]**2)),
                           min_margin_fixed=fixed,min_margin_day_varying=daily.mean(),
                           min_day1=daily[0],min_day2=daily[1],min_day3=daily[2])


def run(score,pred,tag):
    """Called after main scoring with all 63 wells. Only write diagnostic tables."""
    if tag!='main':
        return
    day,dose,well,arm = (np.asarray(score[k]) for k in ('day','dose','well','arm'))
    values = np.asarray(score['values'],dtype=float)
    index = {(d,w):i for i,(d,w) in enumerate(zip(day,well))}
    assert len(index)==len(day)==63 and values.shape==(63,13) and np.isfinite(values).all()
    forecasts = {}
    for name in METHODS:
        p = np.asarray(pred[name])
        assert p.shape==(5,63,4,10) and np.isfinite(p).all()
        mean = p.mean(0)
        forecasts[name] = mean[:,:,-1]-mean[:,:,1]

    pairs,cross,ranking = [],[],[]
    design = np.empty((3,3,3,8))
    error = {name:np.empty((3,3,3)) for name in METHODS}
    scales = np.zeros(3)
    for c,(dose_value,ids) in enumerate(LAYOUT.items()):
        menus,relative = {},{}
        for j,d in enumerate((1,2,3)):
            pos = [0,1,2,3,4,5,6 if d==1 else 7]
            rows = [index[d,ids[k]] for k in pos]
            assert np.all(dose[rows]==dose_value)
            np.testing.assert_array_equal(arm[rows],[0,0,0,1,2,3,int(d==3)])
            v = values[rows][:,[0,4,8,12]]  # b18, b22, b26, b30
            scales[c] = max(scales[c],np.ptp(v[:,1]-v[:,0]))
            weights = (np.arange(4)[:,None]==arm[rows]).astype(float)
            weights /= weights.sum(1,keepdims=True)
            design[c,j] = contrasts(weights @ np.eye(8)[pos])
            level = weights @ v
            menus[d] = level[:,3]-level[:,1]
            observed = contrasts(menus[d])
            fixed = contrasts(np.vstack((v[:3].mean(0),v[3:6])))
            for name,f in forecasts.items():
                error[name][c,j] = contrasts(f[rows].mean(0))-observed
            for k,(a,g) in enumerate(zip(OTHER,contrasts(level))):
                before = g[1]-g[0]
                q = 1 if a==1 else 2
                shared,late = g[q]-g[1],g[3]-g[q]
                assert abs(observed[k]-shared-late)<1.e-10
                pairs.append(dict(day=d,dose=dose_value,against=ARMS[a],gap18=g[0],gap22=g[1],
                                  pre18_22=before,last_common=18+4*q,shared_after22=shared,
                                  after_common=late,observed=observed[k],endpoint_gap=g[3],
                                  affine_removed=late-(2*before if a==1 else shared),
                                  fixed_six_observed=fixed[k,3]-fixed[k,1]))
            if d in (2,3):
                ref = v[[6,3]]-v[:3].mean(0)  # crossing position, permanent 15
                relative[d] = np.stack((ref[:,1]-ref[:,0],ref[:,3]-ref[:,1]))
        for d,y in menus.items():
            ranking.extend(rankings(d,dose_value,y,scales[c]))
        for i,period in enumerate(('pre18_22','change22_30')):
            x2,a2 = relative[2][i]
            x3,a3 = relative[3][i]
            cross.append(dict(dose=dose_value,period=period,crossing_well=ids[7],anchor15=ids[3],
                              fixed_stay='|'.join(map(str,ids[:3])),day2_gap=x2,day3_gap=x3,
                              cross_difference=x3-x2,anchor15_difference=a3-a2,
                              day3_cross_minus_anchor=x3-a3))
    tables = dict(pairs=pairs,cross=cross,ranking=ranking,bounds=list(bounds(error,design,scales)))
    for name,rows in tables.items():
        with Path(f'evidence/position_layout_{name}.csv').open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=['analysis',*rows[0]])
            writer.writeheader()
            writer.writerows(dict(analysis='posthoc',**r) for r in rows)
