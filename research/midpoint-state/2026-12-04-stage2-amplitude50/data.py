"""Sources, prechallenge measurements and full outcome menus."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import importlib.util,os,sys
import numpy as np
import pyreadr
BASE=Path('/root/autodl-tmp')
OLD=BASE/'lcw_midpoint_diagnosis100_20261203'
LUNG=BASE/'lcw_functional_branch30_20261203'
HIST=BASE/'lcw_stage2_core100_20261203/results/predictions.npz'
RAW=Path('raw')
def historical():
    loc=importlib.util.spec_from_file_location('busch_data_original',OLD/'data.py')
    mod=importlib.util.module_from_spec(loc);loc.loader.exec_module(mod)
    wd=os.getcwd()
    try:
        os.chdir(OLD);d=mod.busch()
    finally:os.chdir(wd)
    tr,te=mod.split(d);n=len(d.ids);a=np.arange(len(d.acts))
    bus=SimpleNamespace(name='Busch',ids=np.array(d.ids),start=d.s,middle=d.s+d.delta,y=d.y,context=np.zeros(n,int),prefix=d.protocol,
                 menus=[[(a,y)] for y in d.y],rep=d.repy,acts=d.acts)
    sys.path.insert(0,str(LUNG));from panel import load
    lines,genes,acts,x,par,mid,menus,_=load(LUNG)
    ok=np.flatnonzero(np.isfinite(par).all(1)&np.isfinite(mid).all(1))
    tab=defaultdict(list);gs=[];gidx=[]
    for g in ok:
        ms=[];ix=[]
        for gi,(i,_,_,aa,y) in enumerate(menus):
            if i!=g:continue
            for k,v in zip(aa,y):tab[g,int(k)].append(v)
            if len(aa)>=2:ms.append((aa,y));ix.append(gi)
        gs.append(ms);gidx.append(ix)
    nd=len(ok); yy=np.array([[np.median(tab[g,k]) for k in range(len(acts))] for g in ok])
    assert np.isfinite(yy).all()
    lung=SimpleNamespace(name='lung',ids=np.array(lines)[ok],start=par[ok],middle=mid[ok],context=np.zeros(nd,int),prefix=np.zeros(nd,int),
        y=yy,menus=gs,gidx=gidx,orig=ok,all_pairs=list(combinations(range(len(lines)),2)),acts=[str(a) for a in acts])
    return bus,tr,te,lung

def strong_lung(d,tr,te):
    k=d.all_pairs.index(tuple(d.orig[te]));q=np.load(HIST)
    b=d.y[tr].mean(0);assigned={}
    for j in te:
        for (acts,_),idx in zip(d.menus[j],d.gidx[j]):
            vals=q[f'lung_{k}_{d.orig[j]}_{idx}_shared'][:,0]
            for a,v in zip(acts,vals):
                if a in assigned:assert abs(assigned[a]-v)<1e-10
                assigned[a]=v;b[a]=v
    q.close();return b

def ewing():
    import rdata
    x=pyreadr.read_r(str(RAW/'expr_data_lab.rds'))[None]
    assert np.isfinite(x.values).all() and x.min().min()>=0
    x=np.log1p(1e6*x/x.sum(0))
    dr=rdata.conversion.convert(rdata.parser.parse_file(RAW/'dr_A673.rds'))
    perdate=list(dr.values());groups=[1,3,4,5];stages='ACFI';data={}
    acts=sorted(set(next(iter(perdate[0].values())).coords['dim_1'].values)-{'NaThio'})
    for g in groups:
        for t in stages:
            mat=perdate[ord(t)-65]['R'+str(g)];cols=mat.coords['dim_1'].values; v=mat.values
            vals=np.stack([v[:,cols==a] for a in acts],1)
            assert vals.shape==(7,11,3)
            # Denominator is the same for all choices; retained only on the observed outcome side.
            ref=np.nanmedian(np.nanmean(vals[-1],axis=1))
            assert ref>0
            data[g,t]=(x[t+str(g)].values,-vals/ref)
    def panel(label,steps):
        src=[];mid=[];counts=[];pop=[];context=[]
        for g in groups:
            for a,b in steps:
                src.append(data[g,a][0]);mid.append(data[g,b][0]);counts.append(data[g,b][1]);pop.append(str(g));context.append(a+b)
        vals=np.stack(counts);rows=np.arange(len(vals))
        y=np.nanmean(vals[:,3,:,:],axis=-1)
        assert np.isfinite(y).all(),'incomplete primary menu'
        return SimpleNamespace(name=label,ids=np.array(pop),start=np.stack(src),middle=np.stack(mid),y=y,context=np.array(context),prefix=np.array(context),
              menus=[[(np.arange(11),v)] for v in y],all_doses=vals,acts=acts)
    return panel('Ewing',[('A','C'),('A','F'),('A','I')]),panel('restart',[('C','F'),('F','I')])

