import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import ndtr


ROOT = Path('/root/autodl-tmp')
ARCHIVE = ROOT/'lcw_crossfield50.IxYJUeap'
NATIVE = ROOT/'lcw_branch_native_functional_20261204a'
MODELS = ['unmeasured', 'voi', 'random', 'variance', 'linear', 'swapped', 'synthetic']


def read_panel(tag):
    file=(ARCHIVE if tag=='PDO' else NATIVE)/f'{tag}-input.npz'
    return dict(np.load(file))


def panels(actions):
    order=sorted(range(len(actions)),key=lambda j:hashlib.sha256(('LCW-probe50|'+actions[j]).encode()).digest())
    a,b=np.asarray(order[::2]),np.asarray(order[1::2])
    return ((a,np.sort(b)),(b,np.sort(a)))


def prior(x,idx,train):
    uniform=np.full(len(train),1/len(train))
    if x is None:return uniform
    distance=np.mean((x[train]-x[idx])**2,axis=1)
    scale=np.median(distance)
    if scale<1e-10:return uniform
    ker=np.exp(-(distance-distance.min())/scale)
    return .5*uniform+.5*ker/ker.sum()


def build(d,tr,q,mu,kind):
    x={'uniform':None,'origin':d['start'],'mid':d['mid']}[kind]
    w=prior(x,q,tr)
    observed=d['rep'][tr]
    m=np.nanmean(observed,axis=-1)
    v=m-m.mean(1,keepdims=True)
    u=mu + v - w@v
    variance=np.sum(np.nansum((observed-m[:,:,None])**2,axis=2),axis=0)
    count=np.sum(np.maximum(np.isfinite(observed).sum(2)-1,0),axis=0)
    noise=variance/np.maximum(count,1)
    return u,w,noise,max(.05*float(m.std()),1e-9)


def likelihood(u,w,noise,floor,probe,menu):
    a,b=probe.T
    diff=u[:,a]-u[:,b]
    sd=np.sqrt(noise[a]+noise[b]+floor**2)
    p=np.clip(ndtr(diff/sd),1e-8,1-1e-8)
    joint1=p*w[:,None]
    joint0=(1-p)*w[:,None]
    p1=joint1.sum(0)
    p0=joint0.sum(0)
    mean=u[:,menu].T@w
    # Unnormalised expectations keep small-probability bins numerically stable.
    pos=joint1.T@u[:,menu]; neg=joint0.T@u[:,menu]
    value=np.max(pos,axis=1)+np.max(neg,axis=1)-max(mean)
    var=w@((diff-w@diff)**2)
    states=np.stack((neg/p0[:,None],pos/p1[:,None]))
    return states,np.maximum(value,0.),var,mean,p1,p0,np.max(abs(neg+pos-mean))


def readout_linear(rep,w,probe,menu,mu,tag):
    a,b=probe.T
    if tag=='PDO':
        m=np.nanmean(rep,axis=2)
        z=(m[:,a]>m[:,b]).astype(float)[:,:,None]
        tar=m[:,menu,None]
    else:
        z=(rep[:,a,:]>rep[:,b,:]).astype(float)
        tar=(rep[:,menu,:].sum(2,keepdims=True)-rep[:,menu,:])/(rep.shape[2]-1)
    n=z.shape[-1]
    weights=np.broadcast_to(w[:,None]/n,(len(w),n)).ravel()
    z=z.transpose(0,2,1).reshape(-1,len(a))
    resp=tar.transpose(0,2,1).reshape(-1,len(menu))
    p=weights@z
    slope=((z-p).T*weights)@(resp-weights@resp)
    slope/=((p*(1-p)+.25/len(w))[:,None])
    return np.stack((mu[None,:]-p[:,None]*slope,mu[None,:]+(1-p[:,None])*slope))


def per_record(target,choices,baseline,value):
    # A vector over probes integrates a uniform random choice exactly.
    opt=float(np.max(target))
    loss=opt-target[choices]
    base=opt-target[baseline]
    change=choices!=baseline
    return [float(loss.mean()),float(base-loss.mean()),float(np.mean(value)),float(np.mean(change)),
            float(np.mean(change & (loss<base-1e-10))),float(np.mean(change & (loss>base+1e-10))),
            float(np.mean((base>1e-10)&(loss<1e-10))),float(np.mean((base<1e-10)&(loss>1e-10)))]


KEYS=['regret','actual_gain','predicted_voi','changed','better','worse','corrected','spoiled']


def summarize(vals,ids,stages):
    result={}
    for k,item in vals.items():
        array=np.asarray(item)
        groups=defaultdict(list)
        for i,s in sorted(set(zip(ids,stages))):
            ind=(ids==i)&(stages==s)
            groups[i].append(array[ind].mean(0))
        unit=np.stack([np.mean(v,axis=0) for v in groups.values()])
        avg=unit.mean(0)
        rho=None
        if np.ptp(unit[:,1])>1e-12 and np.ptp(unit[:,2])>1e-12:
            rho=float(np.corrcoef(unit[:,1],unit[:,2])[0,1])
        result[k]=dict(zip(KEYS,avg.tolist()),source_pearson_gain=rho,n=len(array),
            counts={m:float(array[:,j].sum()) for j,m in enumerate(KEYS) if j>=3},
            by_source={str(i):dict(zip(KEYS,v.tolist())) for i,v in zip(groups,unit)})
    return result


def evaluate(tag,out):
    d=read_panel(tag)
    dest=out/tag;dest.mkdir(parents=True,exist_ok=True)
    vals=defaultdict(list);ids=[];stages=[];tower=0.;nprobes=0
    data=[];scenarios=[]
    for fn in sorted((ARCHIVE/'primary'/tag).glob('fold-*.npz')):
        fold=dict(np.load(fn)); tr0=fold['train']
        for q,donor,mu in zip(fold['query'],fold['donor'],fold['direct']):
            tr=tr0[d['stage'][tr0]==d['stage'][q]]
            assert len(tr)>0 and d['stage'][donor]==d['stage'][q] and d['ids'][q]!=d['ids'][donor]
            assert set(d['ids'][tr]).isdisjoint([d['ids'][q],d['ids'][donor]])
            read=d['rep'][q];swapread=d['rep'][donor]
            for side,(pool,menu) in enumerate(panels(d['actions'])):
                probes=np.asarray(list(combinations(pool,2)))
                assert not set(pool)&set(menu)
                for kind in ('uniform','origin','mid'):
                    u,w,noise,floor=build(d,tr,q,mu,kind)
                    states,v,var,mean,p1,p0,err=likelihood(u,w,noise,floor,probes,menu)
                    tower=max(tower,float(err))
                    chosen=int(np.argmax(np.round(v,12)))
                    most_var=int(np.argmax(var))
                    base=int(np.argmax(mu[menu]))
                    assert abs(mean[base]-np.max(mean))<1e-10
                    phantom=int(np.argmax(np.round(p0[chosen]*states[0,chosen]+p1[chosen]*states[1,chosen],12)))
                    reg=readout_linear(d['rep'][tr],w,probes,menu,mu[menu],tag)
                    scenario_id=len(scenarios)
                    scenarios.append((str(fn.name),int(q),int(donor),side,kind,tr.copy(),menu.copy(),probes.copy(),w.copy(),u.copy(),noise.copy(),float(floor),v.copy(),int(chosen),int(most_var)))
                    nprobes+=len(probes)
                    for r in range(1 if tag=='PDO' else read.shape[1]):
                        if tag=='PDO':
                            observed=np.nanmean(read,axis=1);wrong=np.nanmean(swapread,axis=1)
                            future=observed[menu]
                        else:
                            observed=read[:,r];wrong=swapread[:,r]
                            future=np.delete(read[menu],r,axis=1).mean(1)
                        z=(observed[probes[:,0]]>observed[probes[:,1]]).astype(int)
                        zw=(wrong[probes[:,0]]>wrong[probes[:,1]]).astype(int)
                        k=np.arange(len(probes))
                        pick=states[z,k].argmax(1)
                        finite=np.isfinite(observed[pool]).all() and np.isfinite(future).all()
                        assert finite
                        decisions={'unmeasured':([base],[0.]),'voi':([pick[chosen]],[v[chosen]]),
                            'variance':([pick[most_var]],[v[most_var]]),'random':(pick,v),
                            'linear':([int(np.argmax(reg[z[chosen],chosen]))],[v[chosen]]),
                            'swapped':([int(np.argmax(states[zw[chosen],chosen]))],[v[chosen]]),
                            'synthetic':([phantom],[0.])}
                        if kind=='uniform':
                            ids.append(d['ids'][q]);stages.append(d['stage'][q])
                        for method,(choices,pv) in decisions.items():
                            values=per_record(future,np.asarray(choices),base,pv)
                            vals[kind+'_'+method].append(values)
                            data.append((scenario_id,r,method,choices,z[chosen],zw[chosen],values))
    import pickle
    with (dest/'full.pkl').open('wb') as f:pickle.dump((scenarios,data),f)
    return dict(metrics=summarize(vals,np.asarray(ids),np.asarray(stages)),states=len(scenarios),candidate_pairs_shaped=nprobes,
                max_synthetic_marginalization_error=tower,folds=len(list((ARCHIVE/'primary'/tag).glob('fold-*.npz'))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
    res={tag:evaluate(tag,a.out) for tag in ('CHLA9','A673','PDO')}
    (a.out/'summary.json').write_text(json.dumps(res,ensure_ascii=False,allow_nan=False,indent=2))
