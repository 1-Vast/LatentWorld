"""Measure experimental v4 backends on a linked Jerber archive, with fresh CLI smoke fits."""
import argparse
import copy
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def timed(fn, device, repeats=5):
    fn()
    sync(device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    values=[]
    for _ in range(repeats):
        sync(device); begin=time.perf_counter()
        fn()
        sync(device); values.append(time.perf_counter()-begin)
    return dict(seconds=values,median=statistics.median(values),
                gpu_peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None)


def maxdiff(a,b):
    assert a.keys()==b.keys()
    return max((float((a[k]-b[k]).abs().max()) for k in a),default=0.)


def main():
    p=argparse.ArgumentParser()
    for k in ('core','data','base','representation','iris','annotation','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--device',default='cpu');p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device)
    torch.set_num_threads(1);torch.manual_seed(902)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(a.core.resolve()))
    from path_batch import FrozenRows,path_objective
    from src.world.compact import save_checkpoint
    from src.world.data import Archive
    from src.world.training import TrainConfig,file_hash,read
    from src.world.trajectory import load_stepper,paths
    from overlay import install
    from tensor_kernel import measure_tensor
    model,_,stats=load_stepper(a.base,device)
    model.eval().requires_grad_(False)
    for n,v in model.world.transition.named_parameters():
        v.requires_grad_(n.startswith('drift_') or n=='protocol_weights')
    cfg=TrainConfig(batch=24,cap=128,device=a.device)
    archive=Archive(a.data,'endpoint')
    train=paths(archive,'train')
    ids=np.random.default_rng(708).choice(len(train),size=min(len(train),24),replace=False)
    selected=[train[j][(i%2):] for i,j in enumerate(ids)]
    var=dict((n,v) for n,v in model.named_parameters() if v.requires_grad)
    def snapshot():
        return {n:v.detach().cpu().clone() for n,v in var.items()}
    def restore(weights):
        with torch.no_grad():
            for n,v in var.items(): v.copy_(weights[n])
    start=snapshot()
    report=dict(device=a.device,torch=str(torch.__version__),platform=platform.platform(),
                gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                hashes={k:file_hash(getattr(a,k)) for k in ('data','base','representation','iris','annotation')},
                python=platform.python_version(),train_chains=len(train),bench_rows=[v.tolist() for v in selected],
                sample_timings='synchronized warm, no optimizer in R1-3 and R4 timings',native={})
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        mark=time.perf_counter()
        cache=FrozenRows(folder,model,archive,stats,cfg,device,np.flatnonzero(archive.splits!='test'))
        sync(device)
        report['cache']=dict(seconds=time.perf_counter()-mark,bytes=sum(f.stat().st_size for f in folder.glob('*.npy')),
                             rows=len(cache.position),train_rows=int((archive.splits=='train').sum()),
                             validation_rows=int((archive.splits=='val').sum()))
        def backward(chains,mode='cache',micro=None,conf=cfg,seed=218):
            model.zero_grad(set_to_none=True)
            rng=np.random.default_rng(seed)
            micro=micro or len(chains)
            total=0.
            for i in range(0,len(chains),micro):
                part=chains[i:i+micro]
                loss=path_objective(model,archive,part,stats,conf,device,rng,mode,cache)*len(part)/len(chains)
                loss.backward();total=total+loss.detach()
            return total
        refs={}
        for mode in ('serial','group','fuse','cache'):
            restore(start)
            clock=timed(lambda:backward(selected,mode),device,a.repeats)
            loss=float(backward(selected,mode))
            grad={n:v.grad.detach().cpu().clone() for n,v in var.items() if v.grad is not None}
            opt=torch.optim.AdamW(var.values(),lr=cfg.lr)
            torch.nn.utils.clip_grad_norm_(var.values(),1.);opt.step()
            after=snapshot()
            if mode=='serial':
                refs=dict(loss=loss,grad=grad,after=after)
            report['native'][mode]=dict(**clock,paths_s=len(selected)/clock['median'],loss=loss,
                  loss_diff=abs(loss-refs['loss']),gradient_diff=maxdiff(grad,refs['grad']),
                  update_diff=maxdiff(after,refs['after']))
        restore(start)
        for cap in (3,):
            low=replace(cfg,cap=cap)
            native=float(backward(selected,'serial',conf=low))
            fast=float(backward(selected,'cache',conf=low))
            report['sampled_fallback_diff']=abs(native-fast)
        micro_table={}
        for k in (len(selected),max(1,len(selected)//3)):
            restore(start)
            benchmark=timed(lambda:backward(selected,micro=k),device,a.repeats)
            loss=float(backward(selected,micro=k))
            grad={n:v.grad.detach().cpu().clone() for n,v in var.items() if v.grad is not None}
            if not micro_table: fg=grad
            micro_table[str(k)]=dict(**benchmark,loss=loss,gradient_diff=maxdiff(fg,grad))
        report['microbatch']=micro_table
        def train_steps(n,weights,checkpoint=None):
            restore(weights)
            opt=torch.optim.AdamW(var.values(),lr=cfg.lr)
            rng=np.random.default_rng(127)
            restart_at=0
            if checkpoint:
                payload=torch.load(checkpoint,weights_only=True,map_location='cpu')
                if payload['fingerprints']!=report['hashes'] or payload['config']!=signature:
                    raise ValueError('resume archive/encoder/training configuration mismatch')
                restore(payload['weights']);opt.load_state_dict(payload['optimizer'])
                rng.bit_generator.state=payload['numpy'];torch.set_rng_state(payload['torch'])
                if device.type=='cuda': torch.cuda.set_rng_state(payload['cuda'],device)
                restart_at=payload['iteration']
            trace=[]
            for j in range(restart_at,n):
                group=rng.choice(len(train),size=min(16,len(train)),replace=False)
                chains=[train[i][rng.integers(len(train[i])):] for i in group]
                loss=float(backward(chains,micro=5))
                torch.nn.utils.clip_grad_norm_(var.values(),1.);opt.step()
                trace.append(dict(rows=[s.tolist() for s in chains],loss=loss))
            payload=dict(weights=snapshot(),optimizer=opt.state_dict(),numpy=rng.bit_generator.state,
                         torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                         iteration=n,fingerprints=report['hashes'],config=signature)
            return trace,payload
        signature=dict(device=str(device),batch=16,micro=5,lr=cfg.lr,cap=cfg.cap,horizon=2,seed=127,
                       optimized=sorted(var),torch=str(torch.__version__))
        t1,p1=train_steps(6,start)
        t2,p2=train_steps(3,start)
        ckpt=a.out/'restart.pt'
        save_checkpoint(ckpt,p2)
        t3,p3=train_steps(6,start,ckpt)
        report['resume']=dict(trace=t1,replayed_steps=len(t3),sampled_rows_and_losses_identical=t1==t2+t3,
                parameter_diff=maxdiff(p1['weights'],p3['weights']),learned_weight_change=maxdiff(start,p1['weights']),
                checkpoint_bytes=ckpt.stat().st_size)
        cache.arrays.clear()
    report['tensor']=measure_tensor(a.iris,a.annotation,device,a.repeats,timed)
    with tempfile.TemporaryDirectory() as temp:
        checkout=Path(temp)/'core'
        install(a.core,checkout)
        histories={}
        for mode in ('serial','cache'):
            output=Path(temp)/(mode+'.pt')
            cmd=[sys.executable,'-B',str(checkout/'main.py'),'fit-transition','--data',str(a.data.resolve()),
                 '--parent',str(a.representation.resolve()),'--out',str(output),'--batch','8','--steps','3',
                 '--seed','54','--eval-every','3','--device',str(device),'--path-batching',mode]
            subprocess.run(cmd,check=True,capture_output=False,cwd=checkout)
            payload=read(output,'cpu')
            histories[mode]=payload['history']
            pars={k:v.float() for k,v in payload['world_state'].items()}
            if mode=='serial': baseline=pars
            else: e=maxdiff(pars,baseline)
        report['cli']=dict(history=histories,world_state_max_diff=e,steps=3,all_val_chains=True)
    for row in report['native'].values():
        assert row['loss_diff']<1e-4 and row['gradient_diff']<1e-4 and row['update_diff']<2e-4,row
    assert report['resume']['parameter_diff']==0 and report['resume']['sampled_rows_and_losses_identical']
    assert report['sampled_fallback_diff']==0 and report['cli']['world_state_max_diff']<2e-4
    (a.out/'results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print('five rounds verified',report['native']['serial']['paths_s'],report['native']['cache']['paths_s'],flush=True)


if __name__=='__main__':
    main()
