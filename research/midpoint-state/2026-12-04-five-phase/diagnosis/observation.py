"""Replay frozen native LARRY transitions on matched complete, missing and noisy origins."""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def source_state(world, inputs, idx, kept, noise=None, fill=0.):
    x, valid = (t[idx] for t in inputs)
    observed = valid[..., None] & torch.as_tensor(kept, device=x.device)
    if noise is not None:
        x = x + torch.as_tensor(noise,device=x.device)
    return world.initial_state(dict(x=x.masked_fill(~observed,fill), valid=valid, observed=observed))


def predict(world, inputs, idx, kept, mean, sd, noise=None, fill=0.):
    from experiment import duplicate, read, step
    origin = duplicate(source_state(world,inputs,idx,kept,noise,fill))
    middle = step(world,origin,1,48.)
    end = step(world,middle,2,48.)
    return read(world,middle,mean,sd),read(world,end,mean,sd)


def observations(genes):
    yield 'full', np.ones(genes,bool), 0
    for seed in (241,311,487):
        order=np.random.default_rng(seed).permutation(genes)
        for size in (64,32):
            yield f'random{size}_{seed}', np.isin(np.arange(genes),order[:size]), 0
        yield f'noise_{seed}', np.ones(genes,bool), seed
    order=np.random.default_rng(241).permutation(16)
    for size in (64,32):
        yield f'grouped{size}', np.isin(np.arange(genes)//8,order[:size//8]), 0


def fit_masked(world, inputs, ids, d, fold, seed, mean, sd):
    from experiment import square_components,tens
    opt=torch.optim.AdamW(itertools.chain(world.encoder.parameters(),world.decoder.parameters(),
                                          world.transition.parameters()),lr=.001)
    target=tens(d['target'][ids].astype(np.float32))
    valid=[tens((d['count'][ids,j:j+2]>0).all(1)) for j in (1,3)]
    gen=np.random.default_rng(7121+seed+10*fold)
    for it in range(100):
        num=(128,64,128,32)[it%4]
        kept=np.isin(np.arange(128),gen.choice(128,num,replace=False))
        mid,end=predict(world,inputs,ids,kept,mean,sd)
        losses=[square_components(pred[mask],target[mask,j:j+2])[0] for pred,mask,j in zip((mid,end),valid,(1,3))]
        opt.zero_grad(set_to_none=True)
        (sum(losses)/2).backward()
        torch.nn.utils.clip_grad_norm_(world.parameters(),2.)
        opt.step()
    return world.eval()


def main(base,out):
    sys.path.insert(0,str(base))
    from experiment import CONFIG,LatentWorld,prep
    from factorial.run import model as build_residual
    from score import geomed,ridge
    out.mkdir(exist_ok=True,parents=True)
    os.chdir(base); torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    weights=base/'artifacts'
    max_full=max_hidden=max_order=0.
    for fold in range(5):
        d,xs,mean,sd=prep(fold)
        ix=np.arange(len(d['fold']))
        train=ix[d['fold']!=fold]
        enough=(d['count'][:,3:5]>0).all(1)
        tr=ix[enough & (d['fold']!=fold)]
        te=ix[enough & (d['fold']==fold)]
        branch=d['target'][:,3]-d['target'][:,4]
        data={'train':tr,'test':te,'truth':branch[te]}
        members=xs[0][1][te].cpu().numpy()
        for name,kept,noise_seed in observations(128):
            data['mask_'+name]=kept
            noise=np.random.default_rng(noise_seed+fold*1000).normal(0,.25,(*members.shape,128)).astype(np.float32) if noise_seed else None
            q=d['target'][te,0].copy()
            if noise is not None: q+=(noise*members[...,None]).sum(1)/members.sum(1,keepdims=True)*sd.cpu().numpy()
            data['ridge_'+name]=ridge(d['target'][tr,0][:,kept],branch[tr],q[:,kept])
        data['geomed']=np.broadcast_to(geomed(branch[tr]),(len(te),128))
        for seed in (71,103):
            for name,kind,loss in [('state','native','state'),('both','native','both'),('sso','rank3','state'),
                                   ('joint','rank3','both'),('maskfit','native','state')]:
                if kind=='native':
                    w=LatentWorld(CONFIG).cuda()
                    ck=weights/(f'init-{fold}-{seed}.pt' if name=='maskfit' else f'{fold}-{seed}-{loss}.pt')
                    read=torch.load(ck,weights_only=True)
                    w.load_state_dict(read['weights'] if name=='maskfit' else read)
                    if name=='maskfit':
                        fit_masked(w,xs[0],train,d,fold,seed,mean,sd)
                        torch.save(w.state_dict(),out/f'{name}-{fold}-{seed}.pt')
                else:
                    w=build_residual(seed,fold,kind)
                    ck=base/'factorial'/'artifacts'/f'{fold}-{seed}-{kind}-{loss}.pt'
                    w.load_state_dict(torch.load(ck,weights_only=True))
                w.eval()
                with torch.no_grad():
                    for mode,kept,noise_seed in observations(128):
                        noise=np.random.default_rng(noise_seed+fold*1000).normal(0,.25,(*members.shape,128)).astype(np.float32) if noise_seed else None
                        _,y=predict(w,xs[0],te,kept,mean,sd,noise)
                        if mode=='full' and name!='maskfit':
                            arch=np.load(ck.with_suffix('.npz'))
                            pos=np.searchsorted(arch['idx'],te)
                            assert np.array_equal(arch['idx'][pos],te)
                            max_full=max(max_full,float(np.max(abs(y.cpu().numpy()-arch['end'][pos]))))
                        if mode=='random32_241':
                            _,alter=predict(w,xs[0],te,kept,mean,sd,fill=785.)
                            max_hidden=max(max_hidden,float(torch.max(abs(y-alter))))
                            _,alter=predict(w,tuple(x.flip([1]) for x in xs[0]),te,kept,mean,sd)
                            max_order=max(max_order,float(torch.max(abs(y-alter))))
                        data[f'{name}_{seed}_{mode}']=(y[:,0]-y[:,1]).cpu().numpy()
        np.savez_compressed(out/f'fold-{fold}.npz',**data)
    assert max_full<3e-5 and max_hidden==0 and max_order<3e-5
    meta=dict(max_full_archive_difference=max_full,max_change_to_hidden_input=max_hidden,
              max_reordered_cells=max_order,mask_fitted_checkpoints=10)
    (out/'observation_checks.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args(); main(a.base.resolve(),a.out.resolve())
