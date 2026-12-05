"""Original cord-blood clones at three observed times, with a day-3-only RNA input."""
from collections import Counter
import json
import re
import sys

import h5py
import numpy as np

from http_h5 import ByteFile


def strings(a):
    return np.asarray(a).astype('U')


def column(group, name):
    obj = group[name]
    if isinstance(obj, h5py.Group):
        categories = strings(obj['categories'][:])
        codes = obj['codes'][:]
        return np.where(codes >= 0, categories[np.maximum(codes, 0)], '')
    return strings(obj[:])


def describe(node):
    if isinstance(node, h5py.Dataset):
        return dict(shape=node.shape, dtype=str(node.dtype), chunks=node.chunks,
                    compression=node.compression, offset=node.id.get_offset())
    return {'members': list(node), 'attrs': str(dict(node.attrs))}


def count(h):
    obs = h['obs']
    clones, times, labels, batches = [column(obs, k) for k in ('clones','Timepoint','def_lab','Batch')]
    # Author's notebook defines Clone_k as an individual barcode; multi-tag cells are omitted.
    valid = np.array([re.fullmatch(r'Clone_\s*\d+', cl) is not None for cl in clones])
    names = np.unique(clones[valid]); states = np.unique(labels[valid]); days = np.array(['Day3','Day10','Day17'])
    assert set(np.unique(times)) == set(days)
    n = np.zeros((len(names),3,len(states)),dtype=np.int32)
    ii = np.searchsorted(names,clones[valid]); tt=np.argmax(times[valid,None]==days[None,:],axis=1)
    np.add.at(n,(ii,tt,np.searchsorted(states,labels[valid])),1)
    totals=n.sum(2); keep=(totals>=1).all(1); units=names[keep]
    mask=valid & (times=='Day3') & np.isin(clones,units); rows=np.flatnonzero(mask)
    counts_file=dict(n=n[keep],unit=units,block=units,biological_block=np.repeat('cord-blood donor 1',len(units)),
                     time=np.array([3,10,17]),time_hours=np.array([72,240,408]),labels=states,
                     origin_rows=rows,origin_family=np.searchsorted(units,clones[rows]))
    np.savez_compressed('clades-counts.npz',**counts_file)
    d=dict(cells=len(clones),single_barcode_cells=int(valid.sum()), excluded_compound_or_missing=dict(Counter(clones[~valid]).most_common(8)),
           raw_families=len(names), three_time_families=len(units), states=states.tolist(),
           all_tip_min={str(i):int((totals>=i).all(1).sum()) for i in (1,2,3,4)},
           min_one_origin_two_later=int(((totals[:,0]>=1)&(totals[:,1:]>=2).all(1)).sum()),
           retained_observed_cells=n[keep].sum((0,2)).tolist(),
           all_day_libraries={str(k):dict(Counter(batches[times==k])) for k in days})
    open('counts.json','w').write(json.dumps(d,indent=2)); print('COUNTS',d,flush=True)


if __name__=='__main__':
    with h5py.File(ByteFile(),'r') as h:
        if sys.argv[1]=='count': count(h)
        else:
            for path in ['X','raw/X','raw/var','var','layers/seurat']:
                a=h[path];print(path,describe(a),flush=True)
                if isinstance(a,h5py.Group):
                    for key in a: print(path+'/'+key,describe(a[key]),flush=True)
