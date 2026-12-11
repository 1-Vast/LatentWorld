"""Post-hoc diagnostic: estimate output offsets on training donors only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


@torch.no_grad()
def run(args):
    sys.path.insert(0,str(args.core.resolve()))
    from src.world.data import Archive
    from src.world.trajectory import load_stepper, paths
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    exp,_,stats=load_stepper(args.checkpoint,'cuda')
    world=exp.world.eval()
    arc=Archive(args.data,'endpoint')
    panels={}
    for role in ('train','test'):
        a,b=np.array(paths(arc,role)).T
        start=arc.batch(a,stats,'cuda')
        target=arc.batch(b,stats,'cuda')['target']['x'].mean(1).cpu().double().numpy()
        group=arc.data['group_id'][a]
        weights=np.array([1/np.sum(group==g) for g in group])
        panels[role]=dict(state=world.initial_state(start['source']),action=exp.action(start['condition']),
            x=start['source']['x'].mean(1).cpu().double().numpy(),y=target,w=weights/weights.sum())
    def predict(data):
        s=data['state']
        def read(s):
            return world.decode(s['z']).mean(1).cpu().double().numpy()
        orig=read(s)
        u=data['action']
        for h in (456,528):
            s=world.step(s,u,u,elapsed_hours=u.new_full((len(u),),h),event=torch.zeros(len(u),dtype=torch.long,device='cuda'))
        raw=read(s)
        return raw,data['x']+raw-orig
    archive=np.load(args.run/'forecasts.npz',allow_pickle=False)
    train,held=panels['train'],panels['test']
    def score(pred):
        return float(held['w']@np.sqrt(np.mean((pred-held['y'])**2,axis=1)))
    ref=train['w']@train['y']
    mean_score=score(ref)
    common_change=train['w']@(train['y']-train['x'])
    row={}
    saved={}
    for name in ['frozen']+sorted(p.stem for p in args.run.glob('*.pt')):
        if name!='frozen':
            world.transition.load_state_dict(torch.load(args.run/(name+'.pt'),map_location='cuda',weights_only=True))
        tr=predict(train)
        hv=predict(held)
        assert np.max(abs(hv[0]-archive[name+'_open']))<3e-6
        row[name]={}
        for key,observed,forecast in zip(('decoded','anchored'),tr,hv):
            offset=train['w']@(train['y']-observed)
            adjusted=forecast+offset
            row[name][key]=dict(original=score(forecast),calibrated=score(adjusted),
                wins_over_mean=int(np.sum(np.linalg.norm(adjusted-held['y'],axis=1)<np.linalg.norm(ref-held['y'],axis=1))),
                offset_rms=float(np.sqrt(np.mean(offset**2))))
            saved[name+'_'+key]=adjusted
    common_pred=held['x']+common_change
    saved.update(observed=held['y'],reference=ref,common_change=common_pred)
    np.savez_compressed(args.run/'calibrated_forecasts.npz',**saved)
    output=dict(training_mean=mean_score,common_displacement=score(common_pred),methods=row)
    args.out.write_text(json.dumps(output,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('core','data','checkpoint','run','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    run(cli.parse_args())
