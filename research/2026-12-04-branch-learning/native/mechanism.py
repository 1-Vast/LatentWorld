"""Post hoc diagnostics on frozen native checkpoints. No fitting on test outcomes."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import CONFIG, LatentWorld, advance, prep
from score import rmse


@torch.no_grad()
def main():
    records=[]
    for f in range(5):
        d,xs,mu,sigma=prep(f)
        for seed in (71,103):
            for arm in ('state','branch','interaction','both'):
                world=LatentWorld(CONFIG).cuda().eval()
                world.load_state_dict(torch.load(f'artifacts/{f}-{seed}-{arm}.pt',weights_only=True))
                for part,include in [('train',d['fold']!=f),('test',d['fold']==f)]:
                    ix=np.flatnonzero(include&(d['count'][:,3:5]>0).all(1))
                    _,_,_,_,y=advance(world,xs[0],ix,mu,sigma,False)
                    q=(y[:,0]-y[:,1]).cpu().numpy()
                    true=d['target'][ix,3]-d['target'][ix,4]
                    e=q-true
                    a=q-q.mean(0)
                    b=true-true.mean(0)
                    records.append(dict(fold=f,seed=seed,method=arm,part=part,n=len(ix),
                        branch=float(rmse(e).sum()),pred_center_sq=float(np.square(a).sum()),
                        true_center_sq=float(np.square(b).sum()),dot=float((a*b).sum())))
    report={}
    for arm in ('state','branch','interaction','both'):
        for part in ('train','test'):
            g=[x for x in records if x['method']==arm and x['part']==part]
            n=sum(x['n'] for x in g);x2=sum(x['pred_center_sq'] for x in g)
            y2=sum(x['true_center_sq'] for x in g);dot=sum(x['dot'] for x in g)
            report[f'{arm}/{part}']={'branch_rmse':sum(x['branch'] for x in g)/n,
                'rms_pred_over_observed_centered':np.sqrt(x2/y2),'centered_cosine':dot/np.sqrt(x2*y2)}
    Path('mechanism.json').write_text(json.dumps({'pooled':report,'folds':records},indent=2))
    print(report,flush=True)


if __name__=='__main__':
    main()
