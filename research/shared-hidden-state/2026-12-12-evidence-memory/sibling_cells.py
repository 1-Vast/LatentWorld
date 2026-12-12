"""Scoring only. Recover individual descendants in exactly the archived gene order."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from biddy_input import SOURCE_SHA,labels,sparse
from sources import sha


def indices(names,genes):
    lookup={k:i for i,k in enumerate(names)}
    assert len(lookup)==len(names)
    return [lookup[k] for k in genes]


def biddy(d,genes):
    path=Path('incoming/biddy.h5ad')
    assert sha(path)==SOURCE_SHA
    with h5py.File(path) as f:
        time=labels(f['obs'],'time_info')
        x=sparse(f['X'])[:,indices(f['var/_index'][:].astype(str),genes)]
        origins=sparse(f['obsm/X_clone_D0'])[:,d['id']].astype(bool)
    origins.eliminate_zeros()
    cell,group=origins.nonzero()
    assert len(np.unique(cell))==len(cell)
    for day in ('Day12','Day28'):
        k=time[cell]==day
        yield group[k],np.log1p(x[cell[k]].astype(float).toarray())


def iep(d,genes):
    from iep_packets import annotations,LIBRARIES
    meta=json.loads(LIBRARIES.read_text())
    rna,index,ids,*_=annotations(meta)
    assert np.array_equal(ids[d['row']],d['id'])
    held={key:i for i,key in enumerate(d['row'])}
    for day in ('12','21'):
        data=[]
        for r in meta['records']:
            file=Path(r['file'])
            label=file.name.split('_')[1]
            if not label.startswith('B4D'+day+'-'):
                continue
            pairs=[(bc,held[index[key]]) for bc,key in rna[label].items() if index.get(key) in held]
            if not pairs:
                continue
            assert sha(file)==r['sha256']
            bc,group=zip(*pairs)
            with h5py.File(file) as f:
                m=f['matrix']
                idx=indices(m['barcodes'].asstr()[:],bc)
                cols=indices(m['features/id'].asstr()[:],genes)
                x=csr_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=tuple(m['shape'][:][::-1]))[idx]
            total=np.asarray(x.sum(1),float)
            data.append((group,np.log1p(1.e4*x[:,cols].toarray().astype(float)/total)))
        yield tuple(np.concatenate(a) for a in zip(*data))


def moments(name,d,genes):
    gen=biddy if name=='biddy' else iep
    for t,(group,x) in enumerate(gen(d,genes)):
        n=d['n'][:,t]
        np.testing.assert_array_equal(np.bincount(group,minlength=len(n)),n)
        means=np.zeros((len(n),len(genes)))
        np.add.at(means,group,x)
        means/=np.maximum(n[:,None],1)
        np.testing.assert_allclose(means,d['y'][:,t,:len(genes)],rtol=1.e-6,atol=1.e-7)
        idx=np.flatnonzero(n>=2)
        cov=[]
        for i in idx:
            z=x[group==i]-means[i]
            cov.append(z.T@z/(n[i]*(n[i]-1)))
        yield t,idx,means[idx],np.stack(cov)
