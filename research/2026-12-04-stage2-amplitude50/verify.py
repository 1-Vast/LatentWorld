"""Check independent rerun and poison externally held features' outcome labels."""
from pathlib import Path
import json,sys
import numpy as np
from data import ewing
from head import make
from policy import apply
from develop import sha,dump
def poison():
    d,_=ewing();tr=np.flatnonzero(np.isin(d.ids,['1','3']));te=np.flatnonzero(~np.isin(d.ids,['1','3']))
    rows,_=make(d,tr,te);q=np.random.default_rng(407)
    for i in te:
        d.y[i]=q.normal(size=len(d.acts));d.menus[i]=[(np.arange(len(d.acts)),d.y[i])]
        d.all_doses[i]=q.normal(size=d.all_doses[i].shape)
    new,_=make(d,tr,te);lock=json.load(open('lock.json'))['paths'];largest=0.
    for one,two in zip(rows,new):
        for lane in lock:
            for m,pol in lock[lane].items():
                a=apply(one,lane,m,pol)[0];b=apply(two,lane,m,pol)[0]
                largest=max(largest,max(np.max(abs(a[k]-b[k])) for k in a))
    assert largest==0
    return float(largest)
def main(src):
    docs=['base_lock.json','lock.json','results.json','secondary.json','audit.json']
    for n in docs:assert Path(n).read_bytes()==(src/n).read_bytes(),n
    ref=src/'out';new=Path('out')
    assert {p.name for p in ref.iterdir()}=={p.name for p in new.iterdir()}
    n=0;params=0;index=0
    for p in sorted(ref.iterdir()):
        q=new/p.name
        if p.suffix=='.npz':
            with np.load(p) as a,np.load(q) as b:
                assert set(a.files)==set(b.files)
                for k in a.files:np.testing.assert_array_equal(a[k],b[k]);n+=1
        else:
            assert p.read_bytes()==q.read_bytes(),p.name
            if p.suffix=='.pkl':params+=1
            else:index+=1
    receipt=json.load(open('sources.json'))
    for v in receipt['files']:assert sha(v['file'])==v['sha256']
    dump('replay.json',dict(identical_summaries=docs,identical_arrays=n,identical_pickle_archives=params,identical_indices=index,
             source_files=len(receipt['files']),held_label_change=poison(),source=str(src),rerun=str(Path.cwd()),numpy=np.__version__,python=sys.version))
if __name__=='__main__':main(Path(sys.argv[1]))

