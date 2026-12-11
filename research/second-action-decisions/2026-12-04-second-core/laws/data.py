"""Resolve physical wells, dose clocks and unmodified source counts for bolus comparisons."""
import csv
import json
import re
from pathlib import Path

import numpy as np

COUNTS=Path('/root/autodl-tmp/lcw_origin30_20261203.yUxdyC')
HOWARD=Path('/root/autodl-tmp/lcw_culture30_20261203.n3DUWt')
HOURS=(12.,36.,72.)


def arrays(poison=False):
    z=np.load(COUNTS/'trajectories.npz')
    manifest=json.loads((COUNTS/'inputs.json').read_text())
    items=[]
    for r in csv.DictReader((HOWARD/'rows.csv').open()):
        plate=r['plate']
        h=float(r['hour'])
        a=int(r['a'])
        if r['split']=='external':
            next_time=h if a else np.inf
        else:
            next_time=np.inf if 'Treat' in r['protocol'] else 24.*(1+int(re.match(r'\d+',r['protocol'])[0]))
        items.append((plate,r['well'],r['line'],h,a,next_time,r['split']))
    for r in json.loads((COUNTS/'panel.json').read_text()):
        if r['plate']=='Yang14d' and r['h']==334.05:
            items.append(('Yang14d',r['well'],r['line'],334.05,int(r['action']),334.05 if r['action'] else np.inf,'external'))
    assert len(items)==len(set(items))
    data=[]
    for plate,well,line,h,arm,at,split in items:
        t=z[plate+'_t']; counts=z[plate+'_v'][:,np.flatnonzero(z[plate+'_w']==well)[0]]
        oi=np.flatnonzero((t<=0)&(counts>0))[-1]
        ii=np.flatnonzero((t>=t[oi]-26)&(t<=t[oi])&(counts>0))
        mi=np.flatnonzero((t<h-0.05)&(counts>0))[-1]
        if len(ii)<2 or t[oi]-t[ii[0]]<3 or h-t[mi]>11:continue
        o=np.log(counts[oi]);m=np.log(counts[mi]);g=np.polyfit(t[ii]/24,np.log(counts[ii]),1)[0]
        for gap in HOURS:
            ei=np.argmin(np.abs(t-(h+gap)))
            if abs(t[ei]-(h+gap))>5 or counts[ei]<=0 or not np.isfinite(counts[ei]):continue
            if not arm and at<=t[ei]:continue
            end=np.log(counts[ei])
            if poison and split=='external':
                end,m=1000.+ei,900.+mi
            data.append((line,plate,well,manifest[plate]['batch'],split,h,arm,gap,t[oi],t[mi],t[ei],o,g,m,end))
    keys='line plate well batch split h a gap t0 tm te o grow m y'.split()
    d={k:np.array(v) for k,v in zip(keys,zip(*data))}
    groups=np.array([f'{p}/{h:g}/{g:g}' for p,h,g in zip(d['plate'],d['h'],d['gap'])])
    valid=[u for u in np.unique(groups) if len(np.unique(d['a'][groups==u]))==2]
    take=np.isin(groups,valid)
    d={k:v[take] for k,v in d.items()}
    d['group']=groups[take]
    return d
