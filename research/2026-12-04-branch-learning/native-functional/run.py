"""Two genuine v4.1 model steps followed by a scalar functional readout."""
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
RELEASE=Path('/root/autodl-tmp/lcw_world_release_20261204_verify/code')
sys.path.insert(0,str(RELEASE))
from src.world.config import WorldConfig
from src.world.model import LatentWorld, decoded_rna_mean

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
SEEDS=(341,342)
ARMS=('endpoint','branch','direct')


def functional_pairs(e):
    row=e-e.mean(1,keepdim=True)
    return (2*e.shape[1]/(e.shape[1]-1))*row.square().mean()


def group_means(v, stage):
    return torch.stack([v[stage==i].mean(0) for i in range(int(stage.max())+1)])


def tensor(x):
    return torch.tensor(x,dtype=torch.float32)


class Coupled(nn.Module):
    def __init__(self,s,k):
        super().__init__()
        self.s,self.k=s,k
        self.world=LatentWorld(WorldConfig(genes=64,groups=4,width=8,latent=8,heads=1,encoder_depth=1,
            context_depth=1,flow_depth=1,decoder_depth=1,action_dim=s+k,neighbors=1,slots=1,
            latent_noise=0.,modality_dropout=0,dropout=0))
        self.value=nn.Linear(8,1)
        self.register_buffer('tokens',torch.eye(s+k))

    def origin(self,x):
        x=x[:,None,:]
        return self.world.initial_state(dict(x=x,observed=torch.ones_like(x,dtype=torch.bool),
            valid=torch.ones(x.shape[:2],dtype=torch.bool)))

    def advance(self,s,code):
        token=self.tokens[code][:,None]
        return self.world.step(s,token,torch.zeros_like(token),elapsed_hours=None,
            event=torch.ones(len(code),dtype=torch.long),source_kind='pretreatment')

    def menu(self,state):
        b=len(state['z'])
        repeat={k:v.repeat_interleave(self.k,dim=0) for k,v in state.items()}
        codes=torch.arange(self.s,self.s+self.k).repeat(b)
        terminal=self.advance(repeat,codes)
        return self.value(terminal['z'][:,0]).reshape(b,self.k)


def fit(x,mid,y,st,arm,seed):
    torch.manual_seed(seed)
    cols=np.argsort(-(mid.var(0)+(mid-x).var(0)),kind='stable')[:64]
    center=np.vstack((x[:,cols],mid[:,cols])).mean(0)
    scale=np.maximum(np.vstack((x[:,cols],mid[:,cols])).std(0),.2)
    roll=Coupled(len(np.unique(st)),y.shape[1])
    xx=tensor((x[:,cols]-center)/scale)
    mm=tensor((mid[:,cols]-center)/scale)
    y=tensor(y)
    st=torch.as_tensor(st)
    means=group_means(y,st)
    raw=y-means[st]
    unit=raw.square().mean().sqrt().clamp_min(.001)
    yt=raw/unit
    i,j=torch.triu_indices(len(x),len(x),offset=1)
    matched=st[i]==st[j]
    i,j=i[matched],j[matched]
    assert len(i)
    opt=torch.optim.AdamW(roll.parameters(),lr=.003,weight_decay=.01)
    g=None
    for t in range(40):
        current=roll.origin(xx)
        nexts=roll.advance(current,st)
        first=nexts['z']
        delta=first-current['z']
        step2={**nexts,'z':current['z']+group_means(delta,st)[st]} if arm=='direct' else nexts
        u=roll.menu(step2)
        e=u-yt
        state=(decoded_rna_mean(roll.world,nexts)-mm).square().mean()
        branch=functional_pairs(e)
        specific=functional_pairs(e[i]-e[j])
        loss=state+e.square().mean()
        if arm!='endpoint':
            loss=loss+.5*branch+.5*specific
        if t==0 and arm=='branch':
            grad=torch.autograd.grad(branch+specific,first,retain_graph=True)[0]
            g=float(torch.linalg.vector_norm(grad))
            assert g>0 and np.isfinite(g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    roll.eval()
    with torch.no_grad():
        start=roll.origin(xx)
        midp=roll.advance(start,st)
        avg=group_means(midp['z']-start['z'],st)
    return roll,dict(cols=cols,center=center,scale=scale,mean=means,unit=unit,average_shift=avg,gradient=g)


@torch.no_grad()
def predict(roll,aux,x,st,arm,observed=None):
    stage=torch.as_tensor(st)
    xx=tensor((x[:,aux['cols']]-aux['center'])/aux['scale'])
    current=roll.origin(xx)
    first=roll.advance(current,stage)
    base,delta=current['z'],first['z']-current['z']
    bench=aux['mean'][stage]
    def get(z):
        return (bench+aux['unit']*roll.menu({**first,'z':z})).numpy()
    skip=base+aux['average_shift'][stage]
    partner=np.arange(len(x)).reshape(-1,2)[:,::-1].ravel().copy()
    results={arm+'_open':get(skip if arm=='direct' else first['z']),
             arm+'_skip':get(skip), arm+'_swap':get(base+delta[partner]),
             arm+'_rna':decoded_rna_mean(roll.world,first).numpy()}
    if observed is not None:
        rr=tensor((observed[:,aux['cols']]-aux['center'])/aux['scale'])
        real=roll.origin(rr)
        results[arm+'_restart']=get(real['z'])
        results[arm+'_restart_swap']=get(base+(real['z']-base)[partner])
        results[arm+'_rna_truth']=rr.numpy()
    return results


def strong(x,y,st,xt,stage):
    means=np.array([y[st==i].mean(0) for i in range(st.max()+1)])
    centers=np.array([x[st==i].mean(0) for i in range(st.max()+1)])
    denom=np.maximum(x.std(0),.2)
    a=(x-centers[st])/denom
    b=(xt-centers[stage])/denom
    target=y-means[st]
    target-=target.mean(1,keepdims=True)
    gram=a@a.T
    reg=max(float(np.trace(gram)/len(gram)),1e-8)
    return {'common':means[stage],'ridge':means[stage]+(b@a.T)@np.linalg.solve(gram+reg*np.eye(len(a)),target)}


def main(tag, destination):
    destination.mkdir(exist_ok=True)
    weights=destination/'weights'
    weights.mkdir(exist_ok=True)
    d=np.load(ROOT/(tag+'-input.npz'))
    x,mid,rep,ids,st=[d[k] for k in ('start','mid','rep','ids','stage')]
    truth=np.nanmean(rep,axis=-1)
    assert np.isfinite(truth).all()
    out={}
    split=[]
    diags=[]
    for f,hold in enumerate(combinations(np.unique(ids),2)):
        tr=np.flatnonzero(~np.isin(ids,hold))
        phases,stage=np.unique(st[tr],return_inverse=True)
        te=[]
        for phase in phases:
            group=[np.flatnonzero((st==phase)&(ids==n)) for n in hold]
            if all(len(v)==1 for v in group):
                te.extend(int(v[0]) for v in group)
        if not te: continue
        te=np.asarray(te)
        query=np.searchsorted(phases,st[te])
        assert np.all(query[::2]==query[1::2]) and not set(ids[tr]).intersection(ids[te])
        split.append((f,tr,te))
        res=strong(x[tr],truth[tr],stage,x[te],query)
        for arm in ARMS:
            for seed in SEEDS:
                model,aux=fit(x[tr],mid[tr],truth[tr],stage,arm,seed)
                pred=predict(model,aux,x[te],query,arm,observed=mid[te])
                path=weights/f'{tag}_{f}_{arm}_{seed}.pt'
                torch.save(dict(weights=model.state_dict(),aux=aux,train=tr,test=te,phases=phases),path)
                poison=None
                if len(split)==1 and seed==SEEDS[0] and arm=='branch':
                    mid2,y2=mid.copy(),truth.copy()
                    hidden=np.isin(ids,hold)
                    mid2[hidden]=423.0
                    y2[hidden]=-711.0
                    model2,aux2=fit(x[tr],mid2[tr],y2[tr],stage,arm,seed)
                    test=predict(model2,aux2,x[te],query,arm)
                    poison=max(float(np.max(np.abs(v-pred[k]))) for k,v in test.items())
                    assert poison==0
                for key,val in pred.items():
                    res[f'{key}_{seed}']=val
                diags.append(dict(fold=f,arm=arm,seed=seed,first_state_gradient=aux['gradient'],poison=poison))
        for k,v in res.items():
            out.setdefault(k,[]).append(v)
        print(tag,f,len(tr),len(te),flush=True)
    i=np.concatenate([v[2] for v in split])
    out={k:np.concatenate(v) for k,v in out.items()}
    np.savez_compressed(destination/(tag+'.npz'),**out,truth=truth[i],rep=rep[i],ids=ids[i],stage=st[i],
        actions=d['actions'],row=i,partner=i.reshape(-1,2)[:,::-1].ravel(),
        fold=np.concatenate([np.full(len(t),f) for f,_,t in split]))
    receipt=dict(panel=tag,lineages=len(np.unique(ids[i])),menus=len(np.unique(i)),folds=len(split),
        paired_test_rows=len(i),replicates=rep.shape[-1],seeds=list(SEEDS),steps=40,traces=diags,
        release_sha256={n:hashlib.sha256((RELEASE/'src/world'/n).read_bytes()).hexdigest()
            for n in ('model.py','encoder.py','transition.py')})
    (destination/(tag+'-fit.json')).write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=['A673','CHLA9'])
    p.add_argument('--out',type=Path,default=ROOT/'out')
    opt=p.parse_args()
    main(opt.panel,opt.out)
