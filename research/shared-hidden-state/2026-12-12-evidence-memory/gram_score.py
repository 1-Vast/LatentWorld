"""Paired decisions and numerical diagnostics. Never treat technical wells as cohorts."""
import csv
import json
from pathlib import Path

import numpy as np

from gram_inputs import SEEDS,exposure,load,u2os,waiting
from gram_tasks import OUT
from sources import write

SCORES=[]
PAIR=[]
BOUNDS=[]
LINES=[]
SEED=[]
RAW=[]


def csvout(name,rows):
    header=list(dict.fromkeys(k for row in rows for k in row))
    with open('evidence/gram_'+name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def gather(key,n):
    if key in ('gutu','withdraw'):
        return dict(np.load(OUT/(key+'.npz')))
    result={}
    seen=np.zeros(n,int)
    count=3 if key=='date' else 7
    for i in range(count):
        with np.load(OUT/f'{key}{i}.npz') as d:
            idx=d['ids']
            seen[idx]+=1
            for k in d.files:
                if k=='ids':
                    continue
                v=d[k]
                if k not in result:
                    result[k]=np.zeros((len(SEEDS),n,*v.shape[2:]))
                result[k][:,idx]=v
    assert np.all(seen==1)
    return result


def choose(y,p):
    best=np.isclose(p,p.min(axis=-1,keepdims=True),atol=1.e-10,rtol=0)
    win=np.isclose(y,y.min(axis=-1,keepdims=True),atol=1.e-10,rtol=0)
    regret=(best*(y-y.min(axis=-1,keepdims=True))).sum(-1)/best.sum(-1)
    return regret,(best*win).sum(-1)/best.sum(-1)


def metrics(y,p):
    regret,acc=choose(y,p)
    center=lambda x:x-x.mean(-1,keepdims=True)
    return dict(rmse=(y-p)**2,center=(center(y)-center(p))**2,regret=regret,win=acc)


def unit_rows(labels,row):
    values={}
    for key,v in row.items():
        values[key]=np.array([v[labels==line].mean() for line in np.unique(labels)])
    return values


def agg(values):
    out={}
    for k,v in values.items():
        out[k]=np.sqrt(v.mean()) if k in ('rmse','center','timing','cut','curve','day7') else v.mean()
    return out


def compare(key,losses,units):
    allrows={}
    for (method,seed),v in losses.items():
        u=unit_rows(units,v)
        row=dict(task=key,method=method,**agg(u))
        if seed:
            SEED.append(dict(seed=seed,**row))
        else:
            SCORES.append(dict(units=len(set(units)),**row))
            allrows[method]=u
            for i,line in enumerate(np.unique(units)):
                LINES.append(dict(task=key,line=line,method=method,**agg({k:v[[i]] for k,v in u.items()})))
    n=len(set(units))
    if n<4:
        return
    ref=allrows['gram']
    ids=np.random.default_rng(2053).integers(n,size=(20000,n))
    for m,v in allrows.items():
        if m=='gram':
            continue
        for k in ('rmse','regret','timing','center'):
            if k not in v:
                continue
            def f(y):
                val=y[ids].mean(1)
                return val if k=='regret' else np.sqrt(val)
            lo,hi=np.quantile(f(v[k])-f(ref[k]),[.025,.975])
            PAIR.append(dict(task=key,control=m,outcome=k,gain=agg(v)[k]-agg(ref)[k],
                             better=int(sum(v[k]>ref[k])),units=n,lo=lo,hi=hi))


def runs(p):
    for name,y in p.items():
        if name.startswith('state_') or name in ('sensitivity','vehicles'):
            continue
        yield name,0,y.mean(0)
        for seed,row in zip(SEEDS,y):
            yield name,seed,row


def interval(key,question,y,b,c,shared=False):
    # For the mean predictor use one common orientation across fitted nuisance estimates.
    lower,upper=b-abs(c),b+abs(c)
    defined=(lower>0)|(upper<0)
    correct=(y*b>0)
    row=dict(task=key,question=question,comparisons=y.size,sensitivity=np.mean(abs(c)),
             width=2*np.mean(abs(c)),resolved=defined.mean(),included=((y>=lower)&(y<=upper)).mean(),
             accuracy=correct[defined].mean() if defined.any() else None)
    if shared:
        # One and the same residual can move all coordinates at once.
        den=(c*c).sum()
        if den>0:
            g=float((c*(y-b)).sum()/den)
            residual=y-b-c*np.clip(g,-1.,1.)
            row.update(oracle_on_test=g,least_rmse=np.sqrt(np.mean(residual**2)))
    BOUNDS.append(row)


def delay(key):
    measured=key=='measured'
    gutu=key=='gutu'
    if gutu:
        d,ref=u2os()
    else:
        d=waiting(load('early'),(0,1) if key=='joint' else (0,),restart=measured)
    p=gather(key,len(d['x']))
    n=len(set(d['set']))
    arm=1 if measured else 2
    shape=n,arm,len(np.unique(d['a'])),-1
    units=d['line'].reshape(n,-1)[:,0]
    def rel(y,actual=False):
        x=(y+d['offset'][:,None])[:,:,0].reshape(shape)
        q=x[:,:,1:,-1]
        if gutu and actual:
            return q-ref
        return q-x[:,:,:1,-1]
    target=d['y']
    truth=rel(target,True)
    losses={}
    for name,seed,pred in runs(p):
        r=rel(pred)
        x,y=truth[:,-1],r[:,-1]
        row=metrics(x,y)
        if not measured:
            row['timing']=((x-truth[:,0])-(y-r[:,0]))**2
            row['delay_regret'],row['delay_win']=choose(truth.transpose(0,2,1),r.transpose(0,2,1))
        curve=(target-pred)[:,:,0].reshape(shape)
        row['curve']=curve**2
        if not gutu:
            row['cut']=curve[:,-1,:,0 if measured else 3]**2
        losses[name,seed]=row
    compare(key,losses,units)
    if not measured:
        b=rel(p['off'].mean(0))
        c=rel(p['positive'].mean(0))-b
        interval(key,'late',truth[:,-1],b[:,-1],c[:,-1])
        dif=lambda x:x[:,1]-x[:,0]
        interval(key,'delay',dif(truth),dif(b),dif(c))
        # Different alternatives may have different star entries. Every star is feasible.
        lo=b[:,1]-abs(c[:,1])
        hi=b[:,1]+abs(c[:,1])
        certified=np.array([sum(x.min()<v for v in y)==len(y)-1 for x,y in zip(hi,lo)])
        # Certify only if exactly one upper endpoint precedes all competing lower endpoints.
        match=np.argmin(hi,axis=1)==np.argmin(truth[:,1],axis=1)
        BOUNDS.append(dict(task=key,question='best',comparisons=n,resolved=certified.mean(),
                           accuracy=match[certified].mean() if certified.any() else None))
        if key=='single':
            diag=rel(p['gram'].mean(0))
            for label in ('off','drop','origin','average_cut','swap','mismatch','direct','common'):
                z=rel(p[label].mean(0))
                RAW.append(dict(compare=label,abs_delta=np.mean(abs(diag[:,1]-z[:,1])),
                                changed=np.mean(diag[:,1].argmin(1)!=z[:,1].argmin(1)),
                                timing_changed=np.mean(dif(diag)*dif(z)<0)))
    if key=='joint':
        delta=lambda z:z[:,:,1].reshape(shape)[:,-1,:,-1]
        extra={}
        for name,seed,v in runs(p):
            x,y=delta(target),delta(v)
            extra[name,seed]=metrics(x[:,1:]-x[:,:1],y[:,1:]-y[:,:1])
        compare('confluence',extra,units)


def withdraw():
    d=exposure(load('withdraw'))
    p=gather('withdraw',len(d['a']))
    labels=np.unique(d['line'])
    def cube(y):
        # [line*level, arm, observed day]. No averaging across backgrounds before scoring.
        return np.stack([[y[(d['line']==line)&(d['level']==lev)&(d['arm']==arm),:,0].mean(0)
                          for arm in (4,7,100)] for line in labels for lev in [50,100]])
    con=lambda y:y[:,:-1]-y[:,2:]
    target=cube(d['y'])
    true=con(target)
    losses={}
    for name,seed,v in runs(p):
        pred=cube(v)
        r=con(pred)
        row=metrics(target[:,:,-1],pred[:,:,-1])
        row['rmse']=(true[:,:,-1]-r[:,:,-1])**2
        row['curve']=(true[:,:,7:]-r[:,:,7:])**2
        row['day7']=row['rmse'][:,1]
        row['stop_regret'],row['stop_win']=choose(target[:,1:,-1],pred[:,1:,-1])
        losses[name,seed]=row
    compare('withdraw',losses,np.repeat(labels,2))
    baseline=con(cube(p['off'].mean(0)))
    c=con(cube(p['sensitivity'].mean(0)))
    for label,selection in [('stop4',0),('stop7',1),('both',slice(None))]:
        interval('withdraw',label,true[:,selection,-1],baseline[:,selection,-1],c[:,selection,-1],True)
    interval('withdraw','4vs7',*(z[:,0,-1]-z[:,1,-1] for z in (true,baseline,c)),shared=True)
    for line in range(2):
        ids=slice(2*line,2*line+2)
        interval(str(labels[line]),'both',true[ids,:,-1],baseline[ids,:,-1],c[ids,:,-1],True)


def diagnostic():
    params,profiles,times=[],[],[]
    for f in sorted(OUT.glob('*.json')):
        doc=json.loads(f.read_text())
        tick=json.loads((Path('log')/('gram_'+f.stem+'_times.json')).read_text())
        assert len(tick)==len(doc['fits'])
        params.extend(doc['fits'])
        profiles.extend(doc['profiles'])
        times.extend(dict(seconds=t,**s) for t,s in zip(tick,doc['fits']))
    csvout('fits',params)
    csvout('align',profiles)
    e=load('early')
    q=e['y'][...,0]
    # Imbalance before any possible exposure. Two plates can share the biological run.
    pre=(q[...,1]-q[...,0])
    residual=pre[:,:,1:]-pre[:,:,:1]
    panels=sorted(set(zip(e['line'],e['date'],e['phase'])))
    matched=[]
    for line,date,reset in panels:
        mask=(e['line']==line)&(e['date']==date)&(e['phase']==reset)
        if mask.sum()==2:
            delta=(q[mask,...,-1]-q[mask,...,1])
            r=delta[:,:,1:]-delta[:,:,:1]
            matched.append(r)
    y=np.stack(matched)
    late=y[:,:,1]
    diff=y[:,:,1]-y[:,:,0]
    diag=dict(n_pairs=len(y),preplacebo_rms=float(np.sqrt((residual**2).mean())),
              late_plate_rmse=float(np.sqrt(((late[:,0]-late[:,1])**2).mean())),
              delay_plate_rmse=float(np.sqrt(((diff[:,0]-diff[:,1])**2).mean())),
              same_winner=float(np.mean(late[:,0].argmin(-1)==late[:,1].argmin(-1))))
    write('evidence/gram_technical.json',diag)
    timing={}
    for m in sorted(set(v['method'] for v in times)):
        r=[v for v in times if v['method']==m and v['source'].startswith('single')]
        timing[m]=dict(n=len(r),params=r[0]['parameters'],median_seconds=np.median([v['seconds'] for v in r]))
    write('evidence/gram_time.json',timing)


if __name__=='__main__':
    for key in ('single','joint','date','measured','gutu'):
        delay(key)
    withdraw()
    for name,rows in zip(['scores','paired','bounds','lines','seeds','changes'],[SCORES,PAIR,BOUNDS,LINES,SEED,RAW]):
        csvout(name,rows)
    diagnostic()
    print('rows',len(SCORES),'contrasts',len(PAIR))
