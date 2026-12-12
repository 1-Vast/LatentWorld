"""Replay blinded inputs and check baseline separability outside the forecast path."""
from collections import defaultdict
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

import placement_fit as fit
import placement_forecast as fc
from placement_model import REST, SPECS, setup
from sources import sha,write


def unlabelled(poison):
    """Copy input-only roles. Change nominal suffix labels and delete outcome content."""
    d=fit.DATA
    d.mkdir(parents=True)
    keep=['query','train1','train2','train3']
    for key in keep:
        shutil.copy(ROOT/d/(key+'.npz'),d)
    if poison:
        # No target files or actual labels have to be opened to generate the decoys.
        with np.load(d/'query.npz') as z:
            x=z['x']
        labels=np.arange(len(x))%4
        y=np.full((len(x),13),np.nan)
        y[:,:3]=x
        np.savez(d/'score.npz',arm=labels,values=y,boundary=y)
        np.savez(d/'observe.npz',obs=y[:,3:5])
    Path('evidence').mkdir()
    Path('log').mkdir()
    write('evidence/position_inputs.json',dict(roles={p.name:sha(p) for p in d.iterdir()}))
    os.symlink(ROOT/fit.FITS,fit.FITS,target_is_directory=True)
    for tag in ('main','one_a','one_b','boundary'):
        fc.stage(tag,False)
        for p in (fc.ROOT/tag).glob('*.npz'):
            assert sha(p)==sha(ROOT/p)
    return 4


@torch.no_grad()
def check():
    for tag in ('main','one_a','one_b','boundary'):
        fc.verify_seal(tag,'blind')
    tests={}
    for name in ('absent','poison'):
        with TemporaryDirectory(dir=ROOT/'log') as folder:
            os.chdir(folder)
            try:
                tests[name]=unlabelled(name=='poison')
            finally:
                os.chdir(ROOT)
    e=defaultdict(float)
    q=fit.read_role('query')
    for day in (1,2,3):
        f=fit.verify('main',day)
        tr=fit.inputs('main',day)
        s=slice((day-1)*21,day*21)
        x=torch.as_tensor(q['x'][s])
        cs=fc.plans(fit.standard(tr,q['dose'][s]))
        # The distractor switches one block later than the earliest plan.
        distractor=cs[1].clone()
        distractor[:,3:,3:]=cs[1][:,2:-1,3:]
        distractor[:,2,3:]=0.
        for name in SPECS:
            if name in REST:
                continue
            net=fit.restore(f,name)
            op='clear' if name=='cutfit' else 'base'
            p=fc.roll(net,x,cs,op=op).numpy()
            r=fc.roll(net,x,[cs[3],distractor,cs[0],cs[1],cs[2]],op=op).numpy()
            e['distractor']=max(e['distractor'],fc.close(r[:,:,[2,3,4,0]],p))
            e['uninvolved_prefix']=max(e['uninvolved_prefix'],fc.close(r[:,:,1,:3],p[:,:,0,:3]))
            for a,c in enumerate(cs):
                v=fc.roll(net,x,[c],op=op).numpy()[:,:,0]
                e['single']=max(e['single'],fc.close(v,p[:,:,a]))
            perm=np.random.default_rng(day).permutation(len(x))
            pi=fc.roll(net,x[perm],[c[perm] for c in cs],op=op).numpy()
            e['permuted_wells']=max(e['permuted_wells'],fc.close(pi,p[:,perm]))
    write('evidence/position_blind_check.json',dict(identical_npz_runs=tests,
        fields_seen=list(q),max_abs=e,poison='cyclic labels and NaN from block 21'))


def imbalance():
    """Descriptive only, after prediction and scoring. No adjustment to held scores."""
    data=fit.read_role('score')
    y=data['values'][:,:3].reshape(3,3,7,3)
    a=data['arm'].reshape(3,3,7)
    keep=(0,1,3)
    z=y-((a!=2)[...,None]*y).sum(2,keepdims=True)/6
    c=np.stack([((a==k)[...,None]*z).sum(2)/(a==k).sum(2)[...,None] for k in keep],2)
    by_day=[]
    for d in range(3):
        centers=c[[j for j in range(3) if j!=d]].mean(0)
        dist=((z[d,:,:,None,:]-centers[:,None,:,:])**2).sum(-1)
        winners=(dist==dist.min(-1,keepdims=True))
        votes=winners/winners.sum(-1,keepdims=True)
        rates=[votes[...,j][a[d]==k].mean() for j,k in enumerate(keep)]
        by_day.append(dict(day=d+1,arm_recall=rates,balanced=np.mean(rates)))
    z=y-y.mean(2,keepdims=True)
    pairs={}
    for k in (2,3):
        ranks=[]
        for d in range(3):
            for other in range(3):
                if d==other:
                    continue
                x=z[other][a[other]==k]
                diff=((z[d]-x[:,None])**2).sum(-1)
                actual=diff[a[d]==k]
                ranks.extend((diff<actual[:,None]).sum(1)+.5*((diff==actual[:,None]).sum(1)+1))
        pairs[str(k)]=dict(n=len(ranks),mean_rank=np.mean(ranks),first=int(sum(v==1 for v in ranks)))
    write('evidence/position_imbalance.json',dict(arms=keep,days=by_day,
          macro_recall=np.mean([r['balanced'] for r in by_day]),cross_day_held_rank=pairs,
          note='Descriptive associations only. Repeated positions and overlapping days.'))


if __name__=='__main__':
    setup()
    ROOT=Path.cwd()
    {'blind':check,'imbalance':imbalance}[sys.argv[1]]()
