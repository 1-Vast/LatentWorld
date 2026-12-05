"""Frozen CHLA rule evaluated on a second, separately plated melanoma screen."""
from itertools import combinations
from pathlib import Path
import importlib.util,json,os,pickle
import pyreadr,numpy as np
from functional import inputs,mix,measured_direct
from direction import Fold,pack,dump,loss,report
BASE=Path('/root/autodl-tmp');DAT=BASE/'lcw_midpoint_diagnosis100_20261203'
def load():
    spec=importlib.util.spec_from_file_location('busch_source',DAT/'data.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    cwd=Path.cwd()
    try:os.chdir(DAT);v=mod.busch()
    finally:os.chdir(cwd)
    first=pyreadr.read_r(str(BASE/'lcw_switch50_20261203.eNV2CA/panscreen.rds'))[None]
    f=first[(abs(first.Dose.astype(float)-.1)<=1e-6)&(first.Treatment=='Vemurafenib')&first.Name.isin(v.acts)]
    f=f[f.CellLine.isin(v.ids)]
    tab=f.pivot(index='CellLine',columns='Name',values='Toxicity').loc[:,v.acts]
    matched=sorted(set(tab.dropna().index)&set(v.ids))
    assert len(matched)==4
    d=pack(list(zip(v.ids,v.protocol,v.s,v.s+v.delta,v.y)),v.acts,'Busch')
    return d,v,matched,tab
def run(reverse):
    d,v,matched,tab=load();path=json.load(open('locked.json'))['path'];names=['common','direct','direct_full','own','swapped','measured_direct']
    raw={n:[] for n in names+['y','i','j','initial','follow1','follow2']};cases=[]; weights=[]
    for l,r in combinations(matched,2):
        i,j=[v.ids.index(n) for n in [l,r]];ix=np.array([i,j]);pairs=np.stack([ix,ix[::-1]],axis=1)
        yy=v.repy[ix];initial=tab.loc[[l,r]].to_numpy(float)
        if not reverse:
            tr=np.flatnonzero(~np.isin(d.ids,[l,r]));test=initial
        else:
            tr=np.flatnonzero(np.isin(d.ids,list(set(matched)-{l,r})))
            d.y[tr]=tab.loc[d.ids[tr]].to_numpy(float);test=yy.mean(2)
        w={};b,x=inputs(d,tr,pairs,w);f=Fold(d,tr,pairs);own,wrong=mix(b,x,path)
        mat=dict(common=b,direct=f.direct,direct_full=f.direct2,own=own,swapped=wrong,measured_direct=measured_direct(d,tr,pairs))
        for n,t in {**mat,'y':test,'i':ix,'j':ix[::-1],'initial':initial,'follow1':yy[:,:,0],'follow2':yy[:,:,1]}.items():raw[n].append(t)
        weights.append((w,path,tr.tolist(),f.weights))
        for a,c in combinations(range(len(d.acts)),2):
            sg=np.sign(np.stack([initial[:,a]-initial[:,c],yy[:,a,0]-yy[:,c,0],yy[:,a,1]-yy[:,c,1]],axis=1))
            if not(sg[0,0]*sg[1,0]<0 and np.all(sg==sg[:,[0]])):continue
            cases.append({n:bool(np.all(np.sign(t[:,a]-t[:,c])==sg[:,0])) for n,t in mat.items()})
    raw={n:np.concatenate(vv) for n,vv in raw.items()};label='Busch_'+('primary_to_follow' if reverse else 'follow_to_primary')
    np.savez_compressed('out/'+label+'.npz',**raw)
    with open('out/'+label+'_weights.pkl','wb') as f:pickle.dump(weights,f)
    keys=list(zip(d.ids[raw['i']],d.stage[raw['i']]))
    by={n:report(loss(raw['y'],raw[n]),keys) for n in names};assert len(cases)==35
    return dict(source_to_target=label,matched=matched,menu=len(d.acts),stable_pair_coordinates=len(cases),
                strict={n:sum(k[n] for k in cases) for n in names},scores={n:float(np.mean(list(vals.values()))) for n,vals in by.items()},by_origin=by)
if __name__=='__main__':dump('cross_plate.json',[run(False),run(True)])

