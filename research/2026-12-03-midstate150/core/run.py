"""Run locked clone development, full origin holdout and cross-task functional tests."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import pickle

import numpy as np

from adapter import Fold, specifications, valid
from prepare import PANEL

SPECS=list(specifications())
STEP=.30


def write(path,obj):
    Path(path).write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=2)+'\n')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def error(y,p):
    return np.sqrt(np.mean((y-p)**2,axis=-1))


def stratify(ids,patterns,salt,nfold):
    groups=defaultdict(list)
    for k,feature in zip(ids,patterns):
        groups[tuple(feature)].append(int(k))
    part={}
    for pattern,members in groups.items():
        members.sort(key=lambda x:digest(f'{salt}/{x}'))
        shift=int(digest(f'{salt}/{pattern}')[:8],16)%nfold
        for i,id in enumerate(members):
            part[id]=(i+shift)%nfold
    return np.array([part[int(k)] for k in ids])


def clone():
    d=np.load(PANEL)
    c=d['count']; data=d['x']
    x=data[:,0].copy()
    x[c[:,0]==0]=np.nan
    m=data[:,1]-data[:,2]
    m[(c[:,1:3]==0).any(1)]=np.nan
    y=data[:,3]-data[:,4]
    y[(c[:,3:5]==0).any(1)]=np.nan
    halves=np.load('clone-halves.npz')
    rep=halves['half'][:,1]-halves['half'][:,2]
    rep[~(halves['count'][:,1:3]>0).all(1)]=np.nan
    keep=(valid(x)&valid(m)) | (valid(m)&valid(y)) | valid(y) | valid(rep[:,1])
    ids=d['clone'][keep]
    x,m,y,rep=x[keep],m[keep],y[keep],rep[keep]
    pat=np.stack((valid(x),valid(m),valid(y),valid(rep[:,1])),axis=1)
    outer=stratify(ids,pat,'midstate150-outer',3)
    return ids,x,m,y,rep,pat,outer


def choose(fold,dev,truth):
    x=fold.x[dev]
    current={'open':fold.base(x),'direct':np.tile(fold.mean,(len(x),1))}
    dev_arrays={'truth':truth,'origin':current['open'].copy(),'common':current['direct'].copy()}
    logs=[]
    for i,spec in enumerate(SPECS,1):
        fit=fold.candidate(spec)
        candidate=fold.predict(fit,x)
        row={'round':i,'spec':spec}
        for tag in current:
            prior=current[tag]
            trial=prior+STEP*(candidate[tag]-prior)
            change=float(np.max(abs(trial-prior)))
            if change<1e-11:
                raise ValueError(f'inactive round {i} {tag}')
            before=float(error(truth,prior).mean())
            after=float(error(truth,trial).mean())
            passed=after < before-1e-10
            row[tag]=dict(prior=before,trial=after,max_change=change,keep=passed)
            dev_arrays[f'{tag}_{i}']=trial
            if passed:
                current[tag]=trial
        logs.append(row)
    return logs,dev_arrays


def coefficients(events,tag):
    weights=np.zeros(len(SPECS))
    for j,event in enumerate(events):
        if event[tag]['keep']:
            weights*=1-STEP
            weights[j]=STEP
    return weights


def deploy(fold,q,wopen,wdirect):
    x=fold.x[q]; m=fold.m[q]; n=len(q)
    base=fold.base(x)
    common=np.tile(fold.mean,(n,1))
    eff=base*0
    measured=eff.copy(); measured[~valid(m)]=np.nan
    direct=common*(1-wdirect.sum())
    mid=np.tile(fold.mu,(n,1))
    collapsed_max=0.
    # Weight-free incumbent at step zero has no group-specific update.
    for k in np.flatnonzero((wopen!=0)|(wdirect!=0)):
        fit=fold.candidate(SPECS[k]); p=fold.predict(fit,x)
        direct+=wdirect[k]*p['direct']
        eff+=wopen[k]*p['effect']
        mid+=wopen[k]*(p['change']-fold.mu)
        present=valid(m)
        if present.any():
            measured[present]+=wopen[k]*fold.predict(fit,x[present],measured=m[present])['effect']
        if fit['teacher'].kind=='linear':
            teacher,ix=fit['teacher'],fit['ix']
            W=teacher.rows.T@teacher.weight/teacher.scale
            diff=(p['change'][:,ix]-fold.mu[ix])@W
            collapsed_max=max(collapsed_max,float(np.max(abs(diff-p['effect']))))
    skip=base.copy()
    return dict(open=base+eff,direct=direct,common=common,skip=skip,restart=base+measured,
                effect=eff,measured=measured,mid=mid,mean_mid=fold.mu,collapse=np.array(collapsed_max))


def init():
    Path('weights').mkdir(exist_ok=True)
    Path('predictions').mkdir(exist_ok=True)


def development():
    init()
    ids,x,m,y,rep,pat,outer=clone()
    logs=[]
    for f in range(3):
        rest=np.flatnonzero(outer!=f)
        inner=stratify(ids[rest],pat[rest],f'midstate150-inner-{f}',4)
        tr=rest[inner!=0]; dev=rest[(inner==0) & valid(x[rest]) & valid(y[rest])]
        fold=Fold(x,m,y,rep,tr)
        trace,pred=choose(fold,dev,y[dev])
        logs.append(dict(fold=f,dev=ids[dev].tolist(),train=ids[tr].tolist(),n_xm=len(fold.xm),
                         n_my=len(fold.my),n_reliable=fold.repeat_groups,rounds=trace))
        np.savez_compressed(f'predictions/dev{f}.npz',**pred)
    write('lock.json',logs)
    print('Locked',[(len(g['dev']),sum(s['open']['keep'] for s in g['rounds'])) for g in logs],flush=True)


def apply_clone():
    ids,x,m,y,rep,_,outer=clone()
    logs=json.loads(Path('lock.json').read_text())
    for f in range(3):
        tr=np.flatnonzero(outer!=f)
        q=np.flatnonzero((outer==f)&valid(x)&valid(y))
        fold=Fold(x,m,y,rep,tr)
        w=[coefficients(logs[f]['rounds'],t) for t in ('open','direct')]
        pred=deploy(fold,q,*w)
        with open(f'weights/clone{f}.pkl','wb') as fh:
            pickle.dump((fold,w),fh)
        np.savez_compressed(f'predictions/test{f}.npz',**pred,ids=ids[q],y=y[q],m=m[q],train=ids[tr])


def lung():
    d=np.load('lung.npz')
    r=d['replicate']; x=d['x']; names=d['lines']
    rows=json.loads(Path('menus.json').read_text()); na=1+max(row[2] for row in rows)
    y=np.array([[np.median([v for _,gi,ai,v in rows if gi==g and ai==a]) for a in range(na)] for g in range(len(x))])
    # Utility is defined only up to a line-wide offset for within-menu action differences.
    y-=y.mean(1,keepdims=True)
    reps=(r[:,1]-r[:,0])
    m=reps.mean(1)
    logs=json.loads(Path('lock.json').read_text())
    ws=[np.mean([coefficients(f['rounds'],tag) for f in logs],axis=0) for tag in ('open','direct')]
    for fold_id,hold in enumerate(itertools.combinations(range(len(x)),2)):
        q=np.array(hold); tr=np.setdiff1d(np.arange(len(x)),q)
        cols=np.argsort(-x[tr].mean(0),kind='stable')[:128]
        fold=Fold(x[:,cols],m[:,cols],y,reps[:,:2,cols],tr)
        pred=deploy(fold,q,*ws)
        with open(f'weights/lung{fold_id}.pkl','wb') as fh:
            pickle.dump((fold,ws,cols),fh)
        np.savez_compressed(f'predictions/lung{fold_id}.npz',**pred,ids=q,y=y[q],m=m[q][:,cols],train=tr)
    print('Lung:',len(names),'lines and',len(rows),'records.',flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=['develop','confirm'])
    stage=args.parse_args().stage
    if stage=='develop':
        development()
    else:
        apply_clone()
        lung()
