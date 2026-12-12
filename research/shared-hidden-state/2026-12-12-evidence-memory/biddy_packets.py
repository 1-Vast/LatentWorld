"""Materialize a single fold at a time. Never expose recovery flags or annotations in a blind query."""
import json
from pathlib import Path

import numpy as np

from biddy_roles import fingerprint
from sources import sha,write


DATA=Path('studies/biddy_input')
OUT=Path('studies/biddy_packets')


def load(file):
    with np.load(file,allow_pickle=False) as f:
        return dict(f)


def data():
    meta=json.loads((DATA/'manifest.json').read_text())
    for key,h in meta['files'].items():
        assert sha(DATA/key)==h
    base=load(DATA/'registry.npz')
    links=load('studies/biddy_links.npz')
    assert np.array_equal(base['row'],links['row'])
    genes=load(DATA/'genes.npz')
    assert list(genes['days'])==[12,15,21,28]
    inputs=[]
    for j in range(5):
        d=DATA/f'fold{j}'
        a,b=load(d/'query.npz'),load(d/'score.npz')
        assert np.array_equal(a['row'],b['row'])
        assert np.all(base['fold'][a['row']]==j)
        inputs.append(dict(x=a['x'],row=a['row'],y=b['future_rna'][:,[0,3]],
                           n=b['future_n'][:,[0,3]],counts=b['fate_counts']))
    order=np.argsort(np.concatenate([a['row'] for a in inputs]))
    panel={k:np.concatenate([a[k] for a in inputs])[order] for k in inputs[0]}
    assert np.array_equal(panel['row'],base['row'])
    assert np.array_equal(panel['counts'].sum(1),panel['n'][:,1])
    return base,links,genes['genes'],panel


def split(mode,j,base,links,p):
    fold=(base if mode=='legacy' else links)['fold']
    held=np.flatnonzero(fold==j)
    tr=np.flatnonzero(fold!=j)
    if mode=='legacy':
        tr=tr[p['n'][tr,1]>=2]
        tr=tr[np.argsort(base['d0_column'][tr])]
    else:
        assert not set(links['component'][held])&set(links['component'][tr])
    return tr,held


def roles(p,tr,held):
    train=p['x'][tr]
    high=np.argsort(-train.mean(0),kind='stable')[:1024]
    axes=high[np.argsort(-train[:,high].var(0),kind='stable')[:256]]
    panel=p['x'][:,axes[:128]]
    assert len(set(axes))==256
    train=dict(x=panel[tr],y=p['y'][tr][:,:,axes],n=p['n'][tr],counts=p['counts'][tr])
    query=dict(x=panel[held])
    return train,query,axes


def main():
    base,links,genes,p=data()
    raw=json.loads(Path('evidence/biddy_roles.json').read_text())
    assert raw['all_legacy_fields_match']
    receipt=[]
    OUT.mkdir()
    for mode in ('legacy','grouped'):
        for j in range(5):
            tr,te=split(mode,j,base,links,p)
            train,query,axes=roles(p,tr,te)
            # Poison *all* held outcomes including the number of late descendants.
            fake={k:v.copy() if k in ('n','counts','y') else v for k,v in p.items()}
            fake['n'][te]=-1
            fake['counts'][te]=-9
            fake['y'][te]=np.nan
            t2,e2=split(mode,j,base,links,fake)
            again,q,b=roles(fake,t2,e2)
            for x,y in [(tr,t2),(te,e2),(b,axes),(q['x'],query['x'])]:
                np.testing.assert_array_equal(x,y)
            for k in train:
                np.testing.assert_array_equal(again[k],train[k])
            key=fingerprint(genes[axes[:128]])
            if mode=='legacy':
                assert key==raw['legacy'][f'fold{j}']['panel_sha256']
            root=OUT/mode/str(j)
            root.mkdir(parents=True)
            np.savez_compressed(root/'train.npz',**train)
            np.savez_compressed(root/'query.npz',**query)
            np.savez_compressed(root/'observe.npz',y=p['y'][te,0][:,axes[:128]],available=p['n'][te,0]>0)
            np.savez_compressed(root/'score.npz',row=te,y=p['y'][te][:,:,axes],n=p['n'][te],
                                counts=p['counts'][te],component=links['component'][te],
                                id=base['d0_column'][te],linked=links['linked_pair'][te],
                                largest=links['largest'][te])
            np.savez_compressed(root/'genes.npz',genes=genes[axes])
            receipt.append(dict(mode=mode,fold=j,train=len(tr),held=len(te),
                                origin_sha256=key,separate_sha256=fingerprint(genes[axes[128:]])))
    write('evidence/biddy_packets.json',dict(roles=receipt,blind_keys=['x'],poison_equal=True,
          file={str(f):sha(f) for f in sorted(OUT.rglob('*.npz'))}))


if __name__=='__main__':
    main()
