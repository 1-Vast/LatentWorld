"""Estimate the observation change separately and test it on held entire concentration plates."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from data import COUNTS, HOWARD
sys.path.insert(0,'/root/autodl-tmp/lcw_functional_branch30_20261203/deps')
from openpyxl import load_workbook

TREE='https://raw.githubusercontent.com/brocklab/Drug-Response-Dynamics-Model-Calibration/d854c6524c0a65d705924bc2f9ff69e1c3fee1b8/'
EXTERNAL=('GH1825','GH1818','GH1909')
TRAIN=('GH1919','GH1920','GH1910','GH1911','GH1907')
REF={'BT474':35.,'MCF7':75.,'MDA-MB-231':200.}


def read():
    fol=Path('authors');fol.mkdir(exist_ok=True)
    tree=json.loads((HOWARD/'howard-tree.json').read_text())['tree']
    manifest=json.loads((COUNTS/'inputs.json').read_text())
    records=[];audit=[];files=[]
    for v in tree:
        if '-Cell-Count-Data/' not in v['path']:continue
        nm=Path(v['path']).name;plate=nm.split('_')[0]
        if plate not in TRAIN+EXTERNAL:continue
        group=nm.split('_')[1];ref=REF[manifest[plate]['line']]
        if plate in EXTERNAL:
            mm=re.fullmatch(r'([0-9.]+)nM',group)
            if not mm:continue
            dose=min(manifest[plate]['dose_levels'],key=lambda a:abs(a-float(mm[1])))
            next_pulse=np.inf
        else:
            mm=re.fullmatch(r'(\d+)Int',group)
            if not mm or int(mm[1])<2:continue
            dose=ref
            next_pulse=(1+int(mm[1]))*24.
        files.append((v,fol/nm,plate,dose,next_pulse))
    def fetch(item):
        v,f,_,_,_=item
        if not f.exists():f.write_bytes(urlopen(TREE+quote(v['path']),timeout=18).read())
        b=f.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==v['sha']
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(fetch,files))
    z=np.load(COUNTS/'trajectories.npz');seen=set()
    for v,file,p,dose,next_pulse in files:
        t=z[p+'_t'];rw=z[p+'_v'];wells=z[p+'_w']
        cc=np.array(list(load_workbook(file,read_only=True,data_only=True).active.values),float)
        ct=cc[:,0]+t[0];cc=cc[:,1:]
        near=np.argmin(abs(t[:,None]-ct[None,:]),axis=1)
        pre=(t<0)&(abs(ct[near]-t)<1e-5)
        if pre.sum()<4:continue
        A=np.diff(np.log(rw[pre]),axis=0);B=np.diff(np.log(cc[near[pre]]),axis=0)
        with np.errstate(invalid='ignore'):
            md=np.nanmean(abs(A[:,:,None]-B[:,None,:]),axis=0)
        ia,ib=linear_sum_assignment(np.nan_to_num(md,nan=1e6));matched=0
        for wa,cb in zip(ia,ib):
            if md[wa,cb]>=1e-4 or np.sum(np.isfinite(B[:,cb]))<3:continue
            well=wells[wa]
            if (p,well) in seen:raise ValueError((p,well))
            seen.add((p,well));matched+=1
            prewash=np.flatnonzero((t<24)&(t>=0)&(rw[:,wa]>0))
            if len(prewash)<3:continue
            ix=prewash[-1];last=prewash[-3:];actual0=np.flatnonzero((t<=0)&(rw[:,wa]>0))[-1]
            f1=np.polyfit(t[prewash]/24,np.log(rw[prewash,wa]),1)[0];f2=np.polyfit(t[last]/24,np.log(rw[last,wa]),1)[0]
            for h in [0,12,24,48]:
                j=np.flatnonzero(t>=24)[0] if h==0 else np.argmin(abs(t-24-h))
                if t[j]>=next_pulse:continue
                if (h and abs(t[j]-24-h)>5) or max(abs(ct[near[[ix,j]]]-t[[ix,j]]))>1e-5:continue
                if min(rw[[j,ix],wa])<=0 or not np.all(np.isfinite(cc[near[[j,ix]],cb])) or min(cc[near[[j,ix]],cb])<=0:continue
                raw=np.log(rw[j,wa]/rw[ix,wa]);corrected=np.log(cc[near[j],cb]/cc[near[ix],cb])
                records.append((p,manifest[p]['batch'],manifest[p]['line'],well,h,(t[j]-t[ix])/24,dose/REF[manifest[p]['line']],np.log(rw[ix,wa]),f1,f2,np.log(rw[ix,wa]/rw[actual0,wa]),raw,corrected))
        audit.append(dict(file=v['path'],blob=v['sha'],plate=p,matched=matched,n_columns=cc.shape[1]))
    n='plate group line well h time dose logsize grow recent drug_history raw corrected'.split()
    dd={k:np.array(c) for k,c in zip(n,zip(*records))};np.savez_compressed('wash-data.npz',**dd);Path('wash-source.json').write_text(json.dumps(audit,indent=2))


def predict_model(d,tr,te,lam,form,gain):
    t=d['time'];feature=np.column_stack([d['dose'],np.log1p(d['dose']),d['logsize'],d['grow'],d['recent'],d['drug_history'],t,t**2,t*d['grow'],t*d['recent'],t*d['drug_history'],t*np.log1p(d['dose'])])
    extra=np.column_stack([d['h']==v for v in (0,12,24,48)])
    features=np.column_stack([feature,extra]);A=np.column_stack([features]+[features*(d['line']==s)[:,None] for s in REF])
    if form=='cellmean':A=np.column_stack([extra]+[extra*(d['line']==s)[:,None] for s in REF])
    m=A[tr].mean(0);s=np.maximum(A[tr].std(0),.15);A=(A-m)/s;X=A[tr];Z=A[te]
    if form=='kernel':
        subset=np.random.default_rng(817).choice(len(tr),min(len(tr),80),replace=False)
        X=np.column_stack([X,np.exp(-cdist(X,X[subset],'sqeuclidean')/A.shape[1])]);Z=np.column_stack([Z,np.exp(-cdist(Z,A[tr][subset],'sqeuclidean')/A.shape[1])])
    X=np.column_stack([np.ones(len(X)),X]);Z=np.column_stack([np.ones(len(Z)),Z])
    group=d['plate'][tr];w=np.array([1/np.sqrt((group==u).sum()) for u in group]);w/=np.sqrt(np.mean(w*w))
    X*=w[:,None]
    Y=np.stack([d['raw'][tr],d['corrected'][tr],d['raw'][tr]-d['corrected'][tr]],axis=1)
    W=solve(X.T@X+lam*np.eye(X.shape[1]),X.T@(Y*w[:,None]),assume_a='pos');pred=Z@W
    linear=pred[:,1]+pred[:,2];assert np.max(abs(linear-pred[:,0]))<1e-10
    if gain=='direct':ans=pred[:,0]
    elif gain=='signed':ans=pred[:,1]+np.minimum(pred[:,2],0)
    elif gain=='skip':ans=pred[:,1]
    else:ans=linear
    return ans,pred,W


def fit(folder,poison=False):
    d=dict(np.load('wash-data.npz'));alltr=np.flatnonzero(np.isin(d['plate'],TRAIN));test=np.flatnonzero(np.isin(d['plate'],EXTERNAL));assert not set(d['group'][alltr])&set(d['group'][test])
    if poison:d['corrected'][test]=700.;d['raw'][test]=900.
    arts={};settings={};w_archive={}
    for model,forms,kind in [('direct',['linear','kernel'],'direct'),('signed',['linear','kernel'],'signed'),('free',['linear','kernel'],'free'),('no-observation',['linear','kernel'],'skip'),('common',['cellmean'],'direct')]:
        cand=list(itertools.product(forms,[.1,1.,10.,100.]));loss=np.zeros(len(cand))
        for k,(form,l) in enumerate(cand):
            for g in np.unique(d['group'][alltr]):
                tr=alltr[d['group'][alltr]!=g];va=alltr[d['group'][alltr]==g]
                mu,_,_=predict_model(d,tr,va,l,form,kind);loss[k]+=np.mean((mu-d['raw'][va])**2)
        j=int(np.argmin(loss));form,lam=cand[j]
        pred,components,W=predict_model(d,alltr,test,lam,form,kind)
        arts[model]=pred;arts[model+'/components']=components;w_archive[model]=W
        settings[model]=[form,lam,loss[j]/len(np.unique(d['group'][alltr]))]
    fo=Path(folder);fo.mkdir(exist_ok=True);np.savez_compressed(fo/'pred.npz',identities=test,**arts);np.savez_compressed(fo/'weights.npz',**w_archive);(fo/'settings.json').write_text(json.dumps(settings,indent=2))


def evaluate():
    ds=dict(np.load('wash-data.npz'));za=np.load('wash-locked/pred.npz');ix=za['identities'];out={}
    for name in ['wash-replay','wash-poison']:
        rv=np.load(Path(name)/'pred.npz');assert set(rv.files)==set(za.files) and all(np.array_equal(za[k],rv[k]) for k in rv.files)
    for p in EXTERNAL:
        jj=ds['plate'][ix]==p;j=ix[jj];truth=ds['raw'][j];gap=ds['raw'][j]-ds['corrected'][j];short=ds['h'][j]==0
        entry=dict(physical_wells=len(set(ds['well'][j])),samples=len(j),empirical_first_frame_bias=float(gap[short].mean()),fraction_first_negative=float((gap[short]<-1e-8).mean()),fraction_first_positive=float((gap[short]>1e-8).mean()),methods={})
        for m in ('direct','free','signed','no-observation','common'):
            mse=(za[m][jj]-truth)**2;est=za[m+'/components'][jj,2]
            if m=='signed':est=np.minimum(0,est)
            entry['methods'][m]=dict(rmse=float(np.sqrt(mse.mean())),first_rmse=float(np.sqrt(mse[short].mean())),observation_discrepancy_rmse=float(np.sqrt(((gap-est)**2).mean())))
        out[p]=entry
    comp=za['free/components'];same=float(np.max(abs(comp[:,0]-comp[:,1]-comp[:,2])))
    src={f:len(set(zip(ds['plate'][mask],ds['well'][mask]))) for f,mask in [('train',np.isin(ds['plate'],TRAIN)),('test',np.isin(ds['plate'],EXTERNAL))]}
    report=dict(plates=out,overall_equal_plate_rmse={m:float(np.sqrt(np.mean([z['methods'][m]['rmse']**2 for z in out.values()]))) for m in ('direct','free','signed','no-observation','common')},max_free_decomposition_difference=same,n_physical_wells=src,training_batches=sorted(set(ds['group'][np.isin(ds['plate'],TRAIN)])),exact_replay_and_poison_arrays=len(za.files))
    Path('wash-scores.json').write_text(json.dumps(report,indent=2));print(report)


if __name__=='__main__':
    if sys.argv[1]=='prepare':read()
    elif sys.argv[1]=='score':evaluate()
    else:fit(sys.argv[1],len(sys.argv)>2)
