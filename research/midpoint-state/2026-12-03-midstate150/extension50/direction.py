"""Held-subject diagnostic: decompose prediction change into alignment and amplitude."""
from collections import defaultdict
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'predictions'


def terms(y, skip, update):
    remaining=y-skip
    return np.array([np.mean(remaining**2),np.mean(remaining*update),np.mean(update**2),np.mean((remaining-update)**2)])


def report(rows):
    p=np.array([np.mean(v,axis=0) for v in rows.values()]);r,c,u,actual=np.mean(p,axis=0)
    assert abs(r-2*c+u-actual)<1e-7
    return {'units':len(p),'initial_mse':r,'alignment_twice':2*c,'update_squared':u,
            'mse_reduction':r-actual,'remaining_update_cosine':float(c/np.sqrt(max(1e-20,r*u))),
            'relative_rms':float(np.sqrt(u/r)), 'improved_units':int(np.sum(p[:,0]-p[:,3]>1e-12))}


data={};rows=defaultdict(list)
for f in range(3):
    d=np.load(OUT/f'clone{f}.npz')
    for i,k in enumerate(d['ids']): rows[int(k)].append(terms(d['y'][i],d['skip'][i],d['effect'][i]))
data['clone']=report(rows)
menus=defaultdict(list)
for menu,line,action,utility in json.loads(Path('/root/autodl-tmp/lcw_midstate150_core_20261203/menus.json').read_text()):
    menus[line,menu].append((action,utility))
for prefix in ['lung-rna','lung-selected']:
    if not (OUT/f'{prefix}14.npz').exists():continue
    rows=defaultdict(list)
    for f in range(15):
        d=np.load(OUT/f'{prefix}{f}.npz')
        for i,line in enumerate(d['ids']):
            for (g,k),vals in menus.items():
                if g!=line or len(vals)<2:continue
                a,v=zip(*vals);a=np.asarray(a);v=np.asarray(v);l,r=np.triu_indices(len(a),1)
                choose=lambda s:s[a[l]]-s[a[r]]
                rows[int(line)].append(terms(v[l]-v[r],choose(d['skip'][i]),choose(d['effect'][i])))
    data[prefix]=report(rows)
rows=defaultdict(list)
for f in sorted(OUT.glob('crc*.npz')):
    d=np.load(f);i=int(d['hold']);left,right=np.triu_indices(d['y'].shape[1],1)
    diff=lambda k:d[k][i,left]-d[k][i,right]
    rows[f.stem].append(terms(diff('y'),diff('skip'),diff('effect')))
data['crc']=report(rows)
(HERE/'direction.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data))
