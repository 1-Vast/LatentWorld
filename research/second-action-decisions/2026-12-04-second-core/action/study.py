"""Fit a low-rank, response-supervised update using source and measured displacement."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd


def load(name):
    with np.load('panels/'+name+'.npz') as z:
        x,m,y,group,stage,actions=[z[k] for k in ('start','middle','y','group','stage','actions')]
    if name=='PDTX':
        raw=pd.read_csv('raw/input%20data.csv')
        means=raw.groupby(['Model','Previous_treatment','Drug','Concentration']).Response.mean()
        idx=[list(actions).index(s) for s in ['Carboplatin','Paclitaxel','Olaparib']]
        baseline=np.array([[np.trapz(means[int(g),'Untreated',p].sort_index().to_numpy(),np.log10(means[int(g),'Untreated',p].sort_index().index))/300
                            for p in actions[idx]] for g in group])
        d=y[:,idx]-baseline
        y=np.delete(y,idx,axis=1);actions=np.delete(actions,idx)
    else:
        d=m-x
    assert np.isfinite(x).all() and np.isfinite(d).all() and np.isfinite(y).all()
    return dict(x=x,d=d,y=y,g=group,s=stage,a=actions)


def center(v):
    return v-v.mean(1,keepdims=True)


def stage_mean(z,s,tr,rows):
    means={k:z[tr][s[tr]==k].mean(0) for k in set(s[tr])}
    return np.stack([means[t] for t in s[rows]])


def kernel(z,s,tr,rows,typ):
    base=stage_mean(z,s,tr,tr)
    sig=np.maximum(np.std(z[tr],axis=0),.05*np.median(np.std(z[tr],axis=0))+.00001)
    a=(z[tr]-base)/sig
    b=(z[rows]-stage_mean(z,s,tr,rows))/sig
    aa=a@a.T/z.shape[1];ba=b@a.T/z.shape[1]
    scale=max(float(np.mean(np.diag(aa))),1e-9)
    if typ=='rbf':
        ad=np.maximum(np.diag(aa)[:,None]+np.diag(aa)[None,:]-2*aa,0)
        bd=np.maximum((b*b).mean(1)[:,None]+np.diag(aa)[None,:]-2*ba,0)
        aa=np.exp(-ad/(2*scale));ba=np.exp(-bd/(2*scale))
        ba=ba-ba.mean(1,keepdims=True)-aa.mean(0)[None,:]+aa.mean()
        aa=aa-aa.mean(1,keepdims=True)-aa.mean(0)[None,:]+aa.mean()
    else:
        aa/=scale;ba/=scale
    # Sharing half the kernel across protocols guards against tiny protocol groups.
    return aa*(.5+.5*(s[tr,None]==s[None,tr])), ba*(.5+.5*(s[rows,None]==s[None,tr]))


def operator(k,q,lam):
    solve=np.linalg.solve(k+lam*np.eye(len(k)),np.eye(len(k)))
    return k@solve,q@solve


def fit(d,tr,rows):
    x,z,y,s=[d[k] for k in ('x','d','y','s')]
    common=stage_mean(y,s,tr,rows)
    residual=center(y[tr]-stage_mean(y,s,tr,tr))
    families=defaultdict(dict)
    families['common']['stage']=common
    for typ in ('linear','rbf'):
        a,b=kernel(x,s,tr,rows,typ)
        az,bz=kernel(z,s,tr,rows,typ)
        for lam in (.1,1.,4.):
            H,L=operator(a,b,lam)
            M,W=operator(az,bz,lam)
            _,J=operator((a+az)/2,(b+bz)/2,lam)
            cache=L@residual
            key=f'{typ}-{lam}'
            families['direct'][key]=common+cache
            families['direct measured'][key]=common+J@residual
            families['measured displacement'][key]=common+W@residual
            # A training-side reconstruction through observed midpoints; columns
            # are actual second-action contrasts, shared across the whole menu.
            measured=M@residual
            future=H@measured
            _,_,basis=np.linalg.svd(future,full_matrices=False)
            for rank in (1,2,4):
                v=basis[:rank].T
                update=L@measured@v@v.T
                true_update=W@residual@v@v.T
                for retain in (0.,.5,1.):
                    anchor=common+retain*cache
                    tag=f'{key}/{rank}/{retain}'
                    families['update'][tag]=anchor+update
                    families['cache'][tag]=anchor
                    families['read measured'][tag]=anchor+true_update
                    families['ordinary two step'][tag]=anchor+L@measured
    return families


def matches(d,pool):
    g,s=d['g'],d['s']
    for i,j in combinations(pool,2):
        if g[i]!=g[j] and s[i]==s[j]:yield i,j


def choose(d,tr):
    y,g,s=[d[k] for k in ('y','g','s')]
    sums=defaultdict(lambda:defaultdict(float))
    for hold in sorted(set(g[tr])):
        a=tr[g[tr]!=hold];b=tr[g[tr]==hold]
        b=b[np.isin(s[b],s[a])]
        if not len(b) or not len(a):continue
        pred=fit(d,a,b)
        for fam,models in pred.items():
            for key,v in models.items():
                sums[fam][key]+=float(np.mean(center(v-y[b])**2))
    return {f:min(v,key=v.get) for f,v in sums.items()}


def external_lock():
    d=load('CHLA');return choose(d,np.arange(len(d['g'])))


def run(d,lock=None):
    x,y,g,s=[d[k] for k in ('x','y','g','s')]
    predictions=[];groups=[];truth=[];case_ids=[];settings=[];pair_err=defaultdict(list)
    for ca,cb in combinations(sorted(set(g)),2):
        te=np.where(np.isin(g,[ca,cb]))[0];tr=np.where(~np.isin(g,[ca,cb]))[0]
        pairs=list(matches(d,te))
        if not pairs:continue
        rows=np.concatenate(pairs)
        assert set(g[tr]).isdisjoint(g[rows])
        local=choose(d,tr); cfg=lock if lock else local
        desc=fit(d,tr,rows)
        vals={'common':desc['common']['stage'],
              'direct':desc['direct'][cfg['direct']],
              'direct local':desc['direct'][local['direct']],
              'direct measured':desc['direct measured'][cfg['direct measured']],
              'read measured':desc['read measured'][cfg['update']],
              'ordinary two step':desc['ordinary two step'][cfg['ordinary two step']],
              'cache only':desc['cache'][cfg['update']],
              'predict update':desc['update'][cfg['update']]}
        swap=np.arange(len(rows))^1
        vals['swapped update']=vals['cache only']+(vals['predict update']-vals['cache only'])[swap]
        for k,v in vals.items():
            # For each same-history two-source pair, predict the change in
            # within-menu action differences. Each group is counted just once in averaging.
            residual=center((v-y[rows])[::2]-(v-y[rows])[1::2])
            pair_err[k].extend(residual.mean(1)*0 + np.square(residual).mean(1))
        keys=list(vals)
        predictions.extend(np.stack([vals[k] for k in keys],axis=1))
        truth.extend(y[rows]);groups.extend(g[rows]);case_ids.extend([f'{ca}-{cb}:{s[i]}:{g[i]}' for i in rows])
        settings.append({'held':[ca,cb],'local':local,'frozen':cfg})
    pred,truth,groups=np.array(predictions),np.array(truth),np.array(groups)
    group_names=sorted(set(groups)); uniq=len(group_names); metrics={}
    for j,k in enumerate(keys):
        p=pred[:,j]; e=center(p-truth)
        pick=p.argmax(1)
        regret=truth.max(1)-truth[np.arange(len(pick)),pick]
        r=np.array([regret[groups==u].mean() for u in group_names])
        pe=np.array(pair_err[k]);pairgroups=groups.reshape(-1,2)
        mse=np.array([pe[(pairgroups==u).any(1)].mean() for u in group_names])
        dtruth=truth[::2]-truth[1::2]
        dpred=p[::2]-p[1::2]
        flipped=[]; strat=[]
        for y1,y2,p1,p2 in zip(truth[::2],truth[1::2],p[::2],p[1::2]):
            a,b=y1.argmax(),y2.argmax()
            if a!=b:
                flipped.append(float(p1.argmax()==a and p2.argmax()==b))
                strat.append(float((p1[a]>p1[b]) and (p2[b]>p2[a])))
        metrics[k]={'interaction_RMSE':float(np.sqrt(mse.mean())), 'regret':float(r.mean()),
                    'same_history_diff_top_pairs':len(flipped),
                    'both_top':int(sum(flipped)),'both_restricted':int(sum(strat)),
                    'group_mse':mse.tolist(),'group_regret':r.tolist(),
                    'list_RMSE':float(np.sqrt(np.mean([np.square(e[groups==u]).mean() for u in group_names])))}
    deltas={}
    component=np.array(metrics['predict update']['group_mse'])
    for key in ('direct','direct local','cache only','swapped update','ordinary two step','common'):
        diff=component-np.array(metrics[key]['group_mse'])
        deltas[key]=dict(wins=int(np.sum(diff < -1e-14)),n=uniq,mean=float(diff.mean()))
    return dict(groups=list(group_names),rows=len(groups),independent_sources=uniq,scored_pairs=len(groups)//2,
                scores=metrics,paired_difference=deltas,choices=settings,actions=list(d['a'])),dict(pred=pred,truth=truth,
                groups=groups,keys=np.array(keys),case_ids=np.array(case_ids))


if __name__=='__main__':
    lock=external_lock();Path('frozen-config.json').write_text(json.dumps(lock,indent=2))
    for name in ('CHLA','A673','PDTX'):
        d=load(name)
        stats,arrays=run(d,None if name=='CHLA' else lock)
        Path(name+'-scores.json').write_text(json.dumps(stats,indent=2))
        np.savez_compressed(name+'-pred.npz',**arrays)
        print(name,stats['independent_sources'],{k:(round(t['interaction_RMSE'],5),round(t['regret'],5)) for k,t in stats['scores'].items()},flush=True)
