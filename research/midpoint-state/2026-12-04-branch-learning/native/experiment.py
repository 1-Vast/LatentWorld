"""Native two-step branch supervision and locked leave-clone-out controls."""
import argparse
import copy
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

CODE = Path('/root/autodl-tmp/lcw_world_release_20261204_verify/code')
sys.path.insert(0,str(CODE))
from src.world.config import WorldConfig
from src.world.model import LatentWorld, decoded_rna_mean

DEVICE = 'cuda'
CONFIG = WorldConfig(genes=128, groups=16, latent=32, width=32, heads=4,
    encoder_depth=1, decoder_depth=1, context_depth=1, flow_depth=1, slots=2,
    action_dim=2, dropout=0., latent_noise=0.)
ARMS = {'state':(0.,0.,False), 'branch':(.5,0.,False),
        'interaction':(0.,.5,False), 'both':(.5,.5,False),
        'direct-state':(0.,0.,True),'direct-both':(.5,.5,True)}


def square_components(pred, truth):
    """Equal weights across clones and arms. Centering equals all unordered differences."""
    e = pred-truth
    branch = e[:,0]-e[:,1]
    n = len(branch)
    if n < 2: raise ValueError('interaction requires two independent populations')
    return (e.square().mean(), branch.square().mean(),
            (branch-branch.mean(0)).square().mean()*(2*n/(n-1)))


def tens(x):
    return torch.as_tensor(x,device=DEVICE)


def prep(f):
    d = np.load('cells.npz')
    count, x, gids, slots = d['count'],d['values'],d['group'],d['stage']
    train_origin = (d['fold'][gids] != f) & (slots == 0)
    center,scale = x[train_origin].mean(0), np.maximum(.10,x[train_origin].std(0))
    xs=[]
    for s in range(5):
        nmax=int(count[:,s].max())
        vals=np.zeros((len(count),nmax,128),np.float32)
        valid=np.zeros(vals.shape[:2],bool)
        for i in range(len(count)):
            subset=x[(gids==i)&(slots==s)]
            if len(subset):
                vals[i,:len(subset)]=(subset-center)/scale
                valid[i,:len(subset)]=True
        xs.append((tens(vals),tens(valid)))
    return d,xs,tens(center),tens(scale)


def state(world, x, idx):
    z,valid=x[0][idx],x[1][idx]
    return world.initial_state({'x':z, 'observed':valid[...,None].expand_as(z), 'valid':valid})


def select_state(a,indices):
    return {k:v[indices] for k,v in a.items()}


def duplicate(s):
    return {k:v.repeat_interleave(2,dim=0) for k,v in s.items()}


def condition(s,kind,hours):
    n=len(s['z'])
    assert n%2==0
    action=torch.eye(2,device=DEVICE).repeat(n//2,1)[:,None,:]
    elapsed=torch.full((n,),hours,device=DEVICE)
    event=torch.full((n,),kind,device=DEVICE,dtype=torch.long)
    return action, torch.zeros_like(action),elapsed,event


def step(w,s,kind,hours):
    a,a0,t,e=condition(s,kind,hours)
    return w.step(s,a,a0,elapsed_hours=t,event=e)


def read(w,s,mean,scale):
    decoded=decoded_rna_mean(w,s)*scale+mean
    return decoded.reshape(-1,2,len(mean))


def advance(w,x0,idx,mean,scale,direct):
    z=duplicate(state(w,x0,idx))
    m=step(w,z,1,48.)
    end=step(w,z,1,96.) if direct else step(w,m,2,48.)
    return z,m,end,read(w,m,mean,scale),read(w,end,mean,scale)


def train_base(path,fold,seed,xs,idx,mean,scale):
    torch.manual_seed(seed)
    w=LatentWorld(CONFIG).to(DEVICE)
    opt=torch.optim.AdamW(itertools.chain(w.encoder.parameters(),w.decoder.parameters()),lr=.002)
    batch,m=xs[0][0][idx],xs[0][1][idx]
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        st=state(w,xs[0],idx)
        loss=(w.decode(st['z'])[m]-batch[m]).square().mean()
        loss.backward()
        opt.step()
    torch.save({'weights':w.state_dict(),'mean':mean,'scale':scale,'seed':seed,'fold':fold},
               path/f'init-{fold}-{seed}.pt')
    return w


def masked_zmean(st):
    return (st['z']*st['valid'][...,None]).sum(1)/st['valid'].sum(1,keepdim=True)


def to_np(v):
    return v.detach().cpu().numpy()


@torch.no_grad()
def evaluate(w,d,xs,fold,mean,scale,direct,preds):
    test=np.flatnonzero(d['fold']==fold); train=np.flatnonzero(d['fold']!=fold)
    z,m,end,midpred,ep=advance(w,xs[0],test,mean,scale,direct)
    a,b,_,_,_ = advance(w,xs[0],train,mean,scale,direct)
    n=len(test)
    disp=(masked_zmean(m)-masked_zmean(z)).reshape(n,2,-1)
    common=(masked_zmean(b)-masked_zmean(a)).reshape(len(train),2,-1).mean(0)
    result={'idx':test,'truth':d['target'][test], 'count':d['count'][test],
            'clone':d['ids'][test],'fold':np.full(n,fold),'mid':to_np(midpred),
            'end':to_np(ep),'origin_decoded':to_np(read(w,z,mean,scale)),
            'mean_increment':to_np(disp),'train_increment':to_np(common)}
    if direct:
        np.savez_compressed(preds,**result)
        return
    def read_delta(s,change):
        s={**s,'z':s['z']+change.flatten(0,1)[:,None,:]*s['valid'][...,None]}
        return read(w,step(w,s,2,48.),mean,scale)
    result['skip_mean']=to_np(read_delta(m,common[None]-disp))
    result['skip_all']=to_np(read_delta(z,common.expand(n,-1,-1)))
    # Compare every other eligible clone within the same test fold and arm.
    wrong=[]
    for row in range(n):
        wrong.append(to_np(read_delta(m,disp[row:row+1]-disp)))
    result['swap']=np.stack(wrong,1)
    complete=np.flatnonzero((d['count'][test]>0).all(1))
    result['complete']=complete
    reals=[]
    for i in complete:
        arms=[]
        for arm in range(2):
            obs=state(w,xs[1+arm],test[i:i+1])
            s=duplicate(obs)
            out=read(w,step(w,s,2,48.),mean,scale)
            arms.append(to_np(out[0,arm]))
        reals.append(arms)
    result['restart']=np.asarray(reals)
    np.savez_compressed(preds,**result)


def run(args):
    path=Path(args.out);path.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for fold in args.folds:
        d,xs,mean,scale=prep(fold)
        idx=np.flatnonzero(d['fold']!=fold)
        count=d['count'][idx]
        masks=[tens((count[:,j:j+2]>0).all(1)) for j in (1,3)]
        target=tens(d['target'][idx].astype(np.float32))
        for seed in args.seeds:
            base=train_base(path,fold,seed,xs,idx,mean,scale)
            for name,(b,i,direct) in ARMS.items():
                w=copy.deepcopy(base)
                opt=torch.optim.AdamW(itertools.chain(w.encoder.parameters(),w.decoder.parameters(),
                                                       w.transition.parameters()),lr=.001)
                trace=[]
                for it in range(100):
                    opt.zero_grad(set_to_none=True)
                    _,m,_,mid,out=advance(w,xs[0],idx,mean,scale,direct)
                    parts=[square_components(pred[mask], target[mask,start:start+2])
                           for pred,mask,start in zip([mid,out],masks,[1,3])]
                    losses=[(p+b*q+i*r) for p,q,r in parts]
                    objective=sum(losses)/2
                    if not direct and it==0:
                        g=torch.autograd.grad(losses[1],m['z'],retain_graph=True)[0]
                        gradient=float(g.norm())
                        if not gradient>0: raise AssertionError('second horizon did not differentiate first state')
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(w.parameters(),2.)
                    opt.step()
                    if it in (0,49,99): trace.append(float(objective.detach()))
                tag=f'{fold}-{seed}-{name}'
                torch.save(w.state_dict(),path/(tag+'.pt'))
                w.eval()
                evaluate(w,d,xs,fold,mean,scale,direct,path/(tag+'.npz'))
                print(json.dumps({'fold':fold,'seed':seed,'method':name,'loss':trace,
                                  'n':len(idx),'grad_d6_to_d4':None if direct else gradient}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='artifacts')
    p.add_argument('--seeds',type=int,nargs='+',default=[71,103])
    p.add_argument('--folds',type=int,nargs='+',default=list(range(5)))
    run(p.parse_args())
