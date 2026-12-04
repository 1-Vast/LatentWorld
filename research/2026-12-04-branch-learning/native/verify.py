"""Replay all native checkpoints via rollout and the real source cell arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiment import CODE, CONFIG, LatentWorld, ARMS, prep


def read_rna(w,st,mean,scale):
    raw=w.decode(st['z'])*scale+mean
    mask=st['valid'][...,None]
    return ((raw*mask).sum(1)/mask.sum(1)).cpu().numpy()


def maxerr(x,y):
    return float(np.max(abs(x-y)))


@torch.no_grad()
def main():
    checks=[]
    scores=json.loads(Path('scores.json').read_text())
    cache=Path('artifacts')
    ends={name:{seed:[] for seed in (71,103)} for name in ARMS}
    ints={name:{seed:[] for seed in (71,103)} for name in ARMS}
    for fold in range(5):
        d,xs,mean,scale=prep(fold)
        idx=np.flatnonzero(d['fold']==fold)
        x=xs[0][0][idx]; valid=xs[0][1][idx]
        raw={'x':x,'observed':valid[...,None].expand_as(x),'valid':valid}
        eligible=(d['count'][idx,3:5]>0).all(1)
        for seed in (71,103):
            w=LatentWorld(CONFIG).cuda().eval()
            for name,(_,_,direct) in ARMS.items():
                tag=f'{fold}-{seed}-{name}'
                w.load_state_dict(torch.load(cache/(tag+'.pt'),weights_only=True))
                expected=np.load(cache/(tag+'.npz'))
                end=[]; mid=[]
                for arm in (0,1):
                    z=w.initial_state(raw)
                    a=torch.zeros((len(x),1,2),device=x.device)
                    a[:,:,arm]=1
                    zero=torch.zeros_like(a)
                    h=torch.full((len(z['z']),),48.,device=x.device)
                    apply=torch.ones_like(h,dtype=torch.long)
                    middle,late=w.rollout(z,[a,a],[zero,zero],elapsed_hours=[h,h],events=[apply,2*apply])
                    if direct:
                        late,=w.rollout(z,[a],[zero],elapsed_hours=[2*h],events=[apply])
                    mid.append(read_rna(w,middle,mean,scale));end.append(read_rna(w,late,mean,scale))
                mid=np.stack(mid,1);end=np.stack(end,1)
                checks.append(max(maxerr(end,expected['end']),maxerr(mid,expected['mid'])))
                truth=d['target'][idx[eligible],3:5]
                e=(end[eligible]-truth)[:,0]-(end[eligible]-truth)[:,1]
                ends[name][seed].extend(np.linalg.norm(e,axis=1)/np.sqrt(e.shape[-1]))
                diff=np.linalg.norm(e[:,None]-e[None],axis=2)/np.sqrt(e.shape[-1])
                ints[name][seed].extend(diff.sum(1)/(len(e)-1))
    errors=[]
    for key,archive in [('branch',ends),('interaction',ints)]:
        for name,seed_rows in archive.items():
            for seed,rows in seed_rows.items():
                errors.append(abs(np.mean(rows)-scores['scores'][name+'/'+key][str(seed)]))
    assert max(checks)<1.e-4 and max(errors)<1.e-5
    source_hashes={f:hashlib.sha256((CODE/f).read_bytes()).hexdigest()
                   for f in ['src/world/model.py','src/world/transition.py','src/world/encoder.py','src/world/config.py','src/world/generative.py']}
    parsed=[json.loads(l) for l in Path('train.log').read_text().splitlines() if l.startswith('{')]
    grad=[r['grad_d6_to_d4'] for r in parsed if r['grad_d6_to_d4'] is not None]
    assert len(parsed)==60 and min(grad)>0
    poison=[]
    for f in sorted(Path('poison/artifacts').glob('0-71-*.npz')):
        a,b=np.load(f),np.load(cache/f.name)
        for k in ['mid','end','skip_mean','skip_all','swap']:
            if k in a.files:
                poison.append(maxerr(a[k],b[k]))
    if len(poison)!=24 or max(poison)>1.e-5:
        raise AssertionError((len(poison),max(poison,default=None)))
    doc={'native_sources_sha256':source_hashes,'torch':torch.__version__,'device':torch.cuda.get_device_name(),
         'checkpoints_replayed':len(checks),'max_abs_prediction_error':max(checks),'macro_scores_recomputed':len(errors),
         'max_abs_score_error':max(errors),'first_step_gradient_norm_range':[min(grad),max(grad)],
         'poisoned_fold':0,'poisoned_seed':71,'poisoned_forecast_arrays_checked':len(poison),'poisoned_forecast_max_error':max(poison),
         'source_panel':'GSE140802, archive eval-panel.npz; see prepare_cells.py expected digest'}
    Path('verification.json').write_text(json.dumps(doc,indent=2))
    print(json.dumps(doc))


if __name__=='__main__':
    main()
