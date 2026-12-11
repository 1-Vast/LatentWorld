"""Freeze source-held-out directions, base utilities and amplitude policies."""
from pathlib import Path
import hashlib,json,pickle
from itertools import combinations
import numpy as np
from data import historical,strong_lung
from head import make
from policy import buildrows,policies
OUT=Path('out');OUT.mkdir(exist_ok=True)
METHODS=['mse','spo','mixed','two_axes','direct_plus','direct']
LANES=['forecast','measured']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(name,x):Path(name).write_text(json.dumps(x,allow_nan=False,indent=2)+'\n')
def savefit(name,obj):
    with (OUT/(name+'.pkl')).open('wb') as f:pickle.dump(obj,f)
def basehash(rows):
    h=hashlib.sha256()
    for r in rows:
        h.update(np.asarray(r['b'],dtype='<f8').tobytes());h.update(str((r['id'],r['stage'],r['menu'])).encode())
    return h.hexdigest()
def main():
    d,tr,te,lung=historical();ds={'Busch':[],'lung':[]}
    for g in tr:
        rr,w=make(d,tr[tr!=g],[g]);ds['Busch']+=rr;savefit('dev_b_'+str(g),w)
    for k,he in enumerate(combinations(range(len(lung.ids)),2)):
        hh=np.array(he);tt=np.setdiff1d(np.arange(len(lung.ids)),hh)
        rr,w=make(lung,tt,hh,strong_lung(lung,tt,hh));ds['lung']+=rr;savefit('dev_l_'+str(k),w)
    savefit('development_predictions',ds)
    refs={k:basehash(r) for k,r in ds.items()}
    dump('base_lock.json',refs)
    results={}
    for lane in LANES:
        results[lane]={}
        for mode in METHODS:
            rows=buildrows(ds,lane,mode);results[lane][mode]=policies(rows)
    assert refs=={k:basehash(r) for k,r in ds.items()}
    dump('lock.json',dict(paths=results,base_sha=sha('base_lock.json'),protocol=[sha('PROTOCOL.md'),sha('DIRECTIONS.md')],
                          scripts={p:sha(p) for p in ['data.py','head.py','policy.py','develop.py']},declared_primary='mse'))
    print(sha('lock.json'),flush=True)
if __name__=='__main__':main()

