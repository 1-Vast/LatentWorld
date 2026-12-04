"""Matched native state and low-rank fits on fully novel chemical/background cells."""
import argparse
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

from rna import SOURCE, Transfer, groups

sys.path.insert(0,os.environ.get('PHASE_METHOD','/root/autodl-tmp/lcw_phase_method_20261204.qFxzHs'))
sys.path.insert(0,'/root/autodl-tmp/lcw_world_release_20261204_verify/code')
from branch_world import build_world,branch_losses
from src.world.config import WorldConfig
from src.world.model import decoded_rna_mean


def make_world(operator):
    torch.manual_seed(319)
    cfg=WorldConfig(genes=64,width=12,latent=12,groups=6,heads=2,encoder_depth=1,decoder_depth=1,
                    context_depth=1,flow_depth=1,action_dim=129,slots=1,neighbors=1,latent_noise=0.,
                    dropout=0.,modality_dropout=0.)
    return build_world(cfg,operator,3)


def read(world,x,action,mean,scale):
    norm=((x-mean)/scale)[:,None]
    source=world.initial_state(dict(x=norm,observed=torch.ones_like(norm,dtype=torch.bool),
                         valid=torch.ones(norm.shape[:2],dtype=torch.bool)))
    active=action[:,None,:]
    state=world.step(source,active,torch.zeros_like(active),elapsed_hours=torch.full((len(x),),24.),
               event=torch.ones(len(x),dtype=torch.long),source_kind='contemporaneous_control')
    return x+(decoded_rna_mean(world,state)-decoded_rna_mean(world,source))*scale


def fit(kind,bps,batches,x,y,a,center,scale,test):
    model=make_world(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    proto=torch.arange(batches.shape[1]).repeat_interleave(2)
    for rows in batches:
        index=rows.ravel()
        pred=read(model,x[index],a[index],center,scale)
        err,n=branch_losses(pred.reshape(-1,2,64),y[index].reshape(-1,2,64),protocol=proto)
        obj=err['state']+.5*bps*(err['branch']+err['interaction'])
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
    with torch.inference_mode():
        model.eval()
        result=read(model,x[test],a[test],center,scale).numpy()
    return model,result


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=np.load(SOURCE)
    x0,y0,drug,bg,h,fp,dose=[d[n] for n in ('x','y','drug','bg','h','fp','dose')]
    x=torch.tensor(x0,dtype=torch.float32); y=torch.tensor(y0,dtype=torch.float32)
    a=torch.tensor(np.column_stack((fp,np.log10(100*dose)/3)),dtype=torch.float32)
    chem=groups(drug,5)
    quart=d['abcd']; rows=np.flatnonzero(h==24)
    assert (drug[quart[:,0]]==drug[quart[:,2]]).all() and (drug[quart[:,1]]==drug[quart[:,3]]).all()
    assert (bg[quart[:,0]]!=bg[quart[:,2]]).all()
    assert np.all(dose[quart]==dose[quart[:,:1]]) and np.all(d['rep'][quart]==d['rep'][quart[:,:1]])
    curves={}; checks=[]; poison_diff=None
    for f,line in product(range(5),np.unique(bg)):
        allowed=(h==24)&(bg!=line)&(chem!=f)
        test=np.flatnonzero((h==24)&(bg==line)&(chem==f))
        eligible=quart[allowed[quart].all(1)]
        assert len(eligible)
        rng=np.random.default_rng(319)
        batches=eligible[rng.integers(len(eligible),size=(40,6))]
        index=batches.ravel()
        # All estimators use the same sampled wells, including preprocessing.
        center=x[index].mean(0); scale=x[index].std(0).clamp_min(.1)
        tag=f'{f}-{line}'
        np.savez_compressed(out/f'placement-{tag}.npz',rows=batches,test=test,eligible=len(eligible))
        bench=Transfer(x0[index],fp[index],y0[index],dose[index],h[index])
        bench.save(out/f'ridge-{tag}.npz')
        for method in ('vehicle','common','direct'):
            curves.setdefault(method,np.full_like(y0,np.nan))[test]=bench.predict(
                method,x0[test],fp[test],dose[test],h[test])
        for kind,bps in product(('native','lowrank','mlp'),(0,1)):
            name=f'{kind}-{bps}'
            mod,pred=fit(kind,bps,batches,x,y,a,center,scale,test)
            checkpoint=out/f'weights-{tag}-{name}.pt'
            torch.save(dict(model=mod.state_dict(),center=center,scale=scale),checkpoint)
            curves.setdefault(name,np.full_like(y0,np.nan))[test]=pred
            restored=make_world(kind); restored.load_state_dict(torch.load(checkpoint,weights_only=True)['model'])
            restored.eval()
            with torch.inference_mode():
                replay=read(restored,x[test],a[test],center,scale).numpy()
            checks.append(float(np.max(np.abs(replay-pred))))
            if poison_diff is None and kind=='lowrank' and bps:
                bad=y.clone()
                bad[~allowed]=1532.
                _,alt=fit(kind,bps,batches,x,bad,a,center,scale,test)
                poison_diff=float(np.max(np.abs(pred-alt)))
        print(f,line,len(test),len(eligible),flush=True)
    assert max(checks)==0 and poison_diff==0
    np.savez_compressed(out/'pred.npz',rows=rows,**{k:v[rows] for k,v in curves.items()})
    (out/'receipt.json').write_text(json.dumps(dict(replay=len(checks),max_diff=max(checks),
                    poison_diff=poison_diff,device='cpu',torch=torch.__version__),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('native-out'))
    main(p.parse_args().out)
