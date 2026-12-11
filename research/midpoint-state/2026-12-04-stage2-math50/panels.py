"""Read published lineages and existing functional source archives without changing them."""
from pathlib import Path
from itertools import combinations
from contextlib import contextmanager
import csv,gzip,os,sys
import numpy as np
from scipy.io import mmread
from design import raw_ridge

BASE=Path('/root/autodl-tmp')
ROOT=BASE/'lcw_three_tests_20261202a'
BUSCH=BASE/'lcw_midpoint_diagnosis100_20261203'
LUNG=BASE/'lcw_functional_branch30_20261203'
ORIGIN=BASE/'lcw_origin_information50_20261203'
@contextmanager
def inside(path):
    wd=os.getcwd()
    try:
        os.chdir(path); yield
    finally:os.chdir(wd)

def lineages():
    with gzip.open(ROOT/'larry-source/metadata.txt.gz','rt') as stream:
        rows=list(csv.DictReader(stream,delimiter='\t'))
    mat=mmread(ROOT/'larry-source/clone_matrix.mtx.gz').tocsc()
    ok=np.diff(mat.indptr)==1
    source=np.full(len(rows),-1);source[ok]=mat.indices[mat.indptr[:-1][ok]]
    classes=sorted({r['Cell type annotation'] for r in rows})
    arms=sorted({r['Cytokine condition'] for r in rows if float(r['Time point'])==6})
    counts=np.zeros((mat.shape[0],len(arms),len(classes)),int)
    for i,row in enumerate(rows):
        if ok[i] and float(row['Time point'])==6:
            counts[source[i],arms.index(row['Cytokine condition']),classes.index(row['Cell type annotation'])]+=1
    z=np.load(ROOT/'larry.npz'); eligible=z['count'][:,0]>0
    ids=z['clone'][eligible]; remaining=counts[ids]
    for a,b in combinations(range(len(arms)),2):
        n=remaining[:,[a,b]].sum(-1); keep=n.min(1)>0
        spl=z['split'][eligible][keep]
        if (spl=='train').sum()<10 or (spl=='test').sum()<4:continue
        co=remaining[keep][:,[a,b]]
        obs=co/co.sum(-1,keepdims=True)
        perarm=[]
        for arm in [a,b]:
            t=(z['split'][eligible]=='train')&(remaining[:,arm].sum(1)>0)
            raw=remaining[t,arm]
            perarm.append((raw/raw.sum(1,keepdims=True)).mean(0))
        yield (arms[a],arms[b]),dict(x=z['x'][eligible,0][keep], group=ids[keep],split=spl,count=co,obs=obs,
            y=obs[:,0]-obs[:,1],source_n=z['count'][eligible,0][keep],precision=2/(1/n[keep].astype(float)).sum(1),
            marginal=perarm[0]-perarm[1],classes=classes)

def comp_fold(d,tr,va):
    anc=d['obs'][tr].mean(0)
    return dict(x=d['x'][tr],y=d['y'][tr],query=d['x'][va],vy=d['y'][va],
                anchors=anc,base=anc[0]-anc[1],precision=d['precision'][tr])

def busch_data():
    sys.path.insert(0,str(BUSCH))
    from data import busch,split
    with inside(BUSCH):d=busch()
    tr,te=split(d)
    return d,tr,te

def mid_forecast(d,tr,va):
    out=[]
    for j in va:
        idx=tr[d.protocol[tr]==d.protocol[j]]
        if not len(idx):idx=tr
        out.append(raw_ridge(d.s[idx],d.delta[idx],d.s[[j]])[0])
    return np.stack(out)

def func_fold(d,tr,va,base=None):
    base=d.y[tr].mean(0) if base is None else base
    return dict(x=d.delta[tr],y=d.y[tr],query=d.delta[va],vy=d.y[va],
                forecast=mid_forecast(d,tr,va),base=base,precision=np.ones(len(tr)),
                scale=max(float(np.std(d.y[tr]-d.y[tr].mean(1,keepdims=True))),1e-6))

