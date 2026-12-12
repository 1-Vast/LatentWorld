"""One start, two clocks and one endpoint tensor for molecular and fate heads."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from biddy_state import FateWorld,states
from sources import sha,write


torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
SEEDS=(61,419,2053,4099,8209)
TIMES=dict(biddy=(216.,288.,672.),iep=(72.,288.,504.))
FOLDS=dict(biddy=5,iep=2)
MODES=('D0','D','T','R','S','Da','Ta','Drev','Trev','Dswap','Tswap','Dstop','Tstop')
ROOT=Path('studies/direction')


def packets(name,j,kind,group='grouped'):
    path=Path(f'studies/{name}_packets/{group}/{j}/{kind}.npz')
    valid=json.loads(Path(f'evidence/{name}_packets.json').read_text())['file']
    assert sha(path)==valid[str(path)]
    with np.load(path,allow_pickle=False) as f:
        result=dict(f)
    if kind=='query':
        assert list(result)==['x']
    return result


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def prior(counts):
    c=counts[counts.sum(1)>0].astype(np.float64)
    v=(c/c.sum(1,keepdims=True)).mean(0)+.0001/3
    return v/v.sum()


def standard(x):
    return np.stack([x.mean(0),x.std(0).clip(.1)])


def scaling(data):
    x=standard(data['x'].astype(float))
    y=np.stack([standard(data['y'][data['n'][:,t]>0,t].astype(float)) for t in range(2)])
    return x,y,prior(data['counts'])


def advance(net,x,hours,mode,change=None,observed=None):
    """Change only the 12-vector. Start context is identical for every row."""
    a,b,c=hours
    assert mode in 'DTRS' and len(mode)==1
    assert change is None or observed is None
    world=net.world
    n=len(x)
    null=x.new_zeros((n,1,4))
    valid=torch.ones((n,1),dtype=torch.bool)

    def encode(v,h):
        return world.initial_state(dict(x=v[:,None],observed=valid[...,None].expand(n,1,128),
            valid=valid,source_time_hours=x.new_full((n,),h)))

    def step(s,elapsed):
        return world.step(s,null,null,elapsed_hours=x.new_full((n,),elapsed),
                          event=torch.zeros(n,dtype=torch.long))

    first=encode(x,a)
    z=world.state_mean(first)
    if mode=='S':
        return z,z,z
    cut=step(first,b-a) if observed is None else encode(observed,b)
    u=world.state_mean(cut)
    if mode=='D':
        end=step(first,c-a)
    else:
        use=z if mode=='R' else (z+change if change is not None else u)
        end=step(dict(cut,z=use[:,None]),c-b)
    return z,u,world.state_mean(end)


def model(seed,p):
    torch.manual_seed(seed)
    f=FateWorld(128,3)
    f.rna=torch.nn.ModuleList(torch.nn.Linear(12,256) for _ in range(2))
    with torch.no_grad():
        f.readout.bias.copy_(tensor(np.log(p)))
    return f


def molecular(f,u,v,stop=False):
    def readout(layer,z):
        return F.linear(z,layer.weight.detach(),layer.bias.detach()) if stop else layer(z)
    return torch.stack([readout(head,h) for head,h in zip(f.rna,(u,v))],dim=1)


def increments(x,y):
    return torch.stack((y[:,0,:128]-x,y[:,1,:128]-y[:,0,:128]),dim=1)


def angle(pred,truth,mask,kind):
    terms=[]
    for i in (0,1):
        keep=mask[:,i]&(truth[:,i].norm(dim=1)>1.e-8)
        target=truth[keep,i].detach()
        assert len(target)>=2
        if kind=='rev':
            target=-target
        if kind=='swap':
            target=target.roll(1,0)
        terms.append(1-F.cosine_similarity(pred[keep,i],target).mean())
    return sum(terms)*.5


def loss(f,raw,train_x,train_y,yscale,mask,freq,hours,mode):
    _,u,v=advance(f,train_x,hours,mode[0])
    normalized=molecular(f,u,v)
    mse=[(normalized[mask[:,i],i]-train_y[mask[:,i],i]).square().mean() for i in (0,1)]
    ce=-(freq*f.readout(v[mask[:,1]]).log_softmax(-1)).sum(1).mean()
    obj=.375*(ce+mse[1])
    if mode!='D0':
        obj=obj+.25*mse[0]
    if mode[1:] in ('a','swap','rev','stop'):
        measured=raw[1]
        used=molecular(f,u,v,stop=True) if mode.endswith('stop') else normalized
        pred=used*yscale[:,1]+yscale[:,0]
        valid=torch.stack((mask[:,0],mask.all(1)),dim=1)
        obj=obj+.1*angle(increments(raw[0],pred),increments(*raw),valid,mode[1:])
    return obj


def fit(data,hours,mode,seed,steps=32):
    xs,ys,p=scaling(data)
    raw=tensor(data['x']),tensor(np.where(data['n'][:,:,None]>0,data['y'],0.))
    x=tensor((data['x']-xs[0])/xs[1])
    ys0=tensor(ys)
    y=(raw[1]-ys0[:,0])/ys0[:,1]
    mask=torch.as_tensor(data['n']>0)
    c=data['counts'][data['n'][:,1]>0]
    assert np.array_equal(data['counts'].sum(1),data['n'][:,1])
    freq=tensor(c/c.sum(1,keepdims=True))
    f=model(seed,p)
    opt=torch.optim.AdamW(f.parameters(),lr=.002,weight_decay=.02)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        obj=loss(f,raw,x,y,ys0,mask,freq,hours,mode)
        obj.backward()
        opt.step()
    assert torch.isfinite(obj)
    return f.eval(),float(obj.detach()),sum(p.numel() for p in f.parameters() if p.grad is not None)


def checkpoint(name,j,seed,mode):
    return ROOT/name/'weights'/str(j)/str(seed)/(mode+'.npz')


def restore(name,j,seed,mode):
    f=model(seed,np.ones(3)/3)
    with np.load(checkpoint(name,j,seed,mode),allow_pickle=False) as w:
        f.load_state_dict({k:torch.as_tensor(v) for k,v in w.items()})
    return f.eval()


def train(name,j):
    data=packets(name,j,'train')
    runs=[]
    for seed in SEEDS:
        for mode in MODES:
            path=checkpoint(name,j,seed,mode)
            path.parent.mkdir(parents=True,exist_ok=True)
            start=time.perf_counter()
            net,obj,active=fit(data,TIMES[name],mode,seed)
            elapsed=time.perf_counter()-start
            np.savez_compressed(path,**{k:v.numpy() for k,v in net.state_dict().items()})
            runs.append(dict(seed=seed,mode=mode,active=active,final_train=obj,sha256=sha(path)))
            print(j,seed,mode,round(elapsed,4),flush=True)
    write(ROOT/name/'weights'/str(j)/'receipt.json',runs)


def smoke():
    a=np.random.default_rng(114)
    n=16
    data=dict(x=a.random((n,128)),y=a.random((n,2,256)),counts=a.integers(1,4,(n,3)))
    data['n']=np.stack((np.ones(n,int),data['counts'].sum(1)),axis=1)
    data['n'][3,0]=0
    data['y'][3,0]=np.nan
    f=model(246,np.ones(3)/3)
    x=tensor(data['x'])
    report={'params':sum(v.numel() for v in f.parameters()),'train':{},'grad':{}}
    for path,ref in zip('DTRS',('direct','roll','reset','static')):
        z,u,v=advance(f,x,TIMES['biddy'],path)
        expected=states(f,x,ref)
        for value,k in zip((z,u,v),('z0','predicted','z28')):
            torch.testing.assert_close(value,expected[k])
        if path!='S':
            g=torch.autograd.grad(v[:,0].sum(),u,allow_unused=True)[0]
            assert (g is not None)==(path=='T')
            report['grad'][path]=float(g.norm()) if g is not None else None
    xx=tensor(data['y'][:,1,:128])
    for kwargs in (dict(observed=xx),dict(change=x[:,:12])):
        v=advance(f,x,TIMES['biddy'],'T',**kwargs)[2]
        torch.testing.assert_close(v,states(f,x,**kwargs)['z28'])
    y=tensor(np.nan_to_num(data['y']))
    for stop in (True,False):
        _,u,v=advance(f,x,TIMES['iep'],'T')
        pred=increments(x,molecular(f,u,v,stop))
        obj=angle(pred,increments(x,y),torch.ones((n,2),dtype=torch.bool),'a')
        cut,w=torch.autograd.grad(obj,[u,f.rna[1].weight],allow_unused=True)
        assert cut.norm()>0 and (w is None)==stop
        report['grad']['state_only' if stop else 'both']=float(cut.norm())
    for mode in MODES:
        f,obj,active=fit(data,TIMES['biddy'],mode,61,steps=2)
        report['train'][mode]=[obj,active]
    write('evidence/direction_smoke.json',report)


if __name__=='__main__':
    if sys.argv[1]=='smoke':
        smoke()
    else:
        for j in map(int,sys.argv[2:]):
            train(sys.argv[1],j)
