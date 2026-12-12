"""Learn two ordered gains by backpropagating through conditional moments."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from family_tasks import FAMILIES,HORIZONS
from fit_bounded import subset
from fit_conditional import schedule
from pooled import KINDS,Gains,loss
from pooled_tasks import build
from sources import sha,write
from training import SEEDS


def fit(data,jobs,seed,kind,out):
    torch.manual_seed(seed)
    model = Gains().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.003,foreach=False)
    metrics = []
    for h,idx in jobs:
        src = data[h]
        batch = subset((*src[:6],()) if kind=='direct' else src,idx)
        pred = model(batch,kind)
        objective,mse = loss(pred,batch[1],batch[2])
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
        opt.step()
        metrics.append(torch.stack([objective.detach(),mse[:,0].detach().mean(),
                                    mse[:,-1].detach().mean(),norm.detach()]))
    x = torch.stack(metrics).cpu().numpy()
    assert np.isfinite(x).all() and all(p.isfinite().all() for p in model.parameters())
    assert x[:,3].max()>0
    torch.save(model.cpu().state_dict(),out)
    return dict(steps=len(jobs),counts={str(i):sum(h==i for h,_ in jobs) for i in HORIZONS},
                first=x[0].tolist(),last=x[-1].tolist(),mean=x.mean(0).tolist(),
                weights=sha(out),parameters=sum(p.numel() for p in model.parameters()))


def read(exclude,kind):
    root = Path('pooled_fits')
    ledger = json.loads(Path('evidence',f'pooled_{exclude}.json').read_text())
    models = []
    for seed in SEEDS:
        path = root/f'{exclude}_{kind}_{seed}.pt'
        assert sha(path)==ledger[path.name]['weights']
        model = Gains()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        models.append(model.double().eval())
    return models


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    data,inventory,lengths = build(args.smoke)
    root = Path('pooled_pilot' if args.smoke else 'pooled_fits')
    root.mkdir(exist_ok=True)
    write(Path('evidence',root.name+'_tasks.json'),lengths)
    for exclude in (['blood'] if args.smoke else args.exclude):
        ledger = Path('evidence')/('pooled_'+('pilot_' if args.smoke else '')+exclude+'.json')
        log = json.loads(ledger.read_text()) if ledger.exists() else {}
        for seed in (SEEDS[:1] if args.smoke else SEEDS):
            if args.smoke:
                rng = np.random.default_rng(seed)
                jobs = [(h,torch.as_tensor(rng.integers(40,size=32),device='cuda')) for h in HORIZONS*2]
            else:
                jobs = schedule(data,inventory,exclude,seed,False)
            for kind in KINDS:
                dest = root/f'{exclude}_{kind}_{seed}.pt'
                if dest.name in log:
                    assert sha(dest)==log[dest.name]['weights']
                    continue
                now = time.monotonic()
                report = fit(data,jobs,seed,kind,dest)
                log[dest.name] = report
                write(ledger,log)
                print(dest.name,'objective, first and last MSE, grad',report['mean'],
                      'seconds',round(time.monotonic()-now,2),
                      'peak GB',round(torch.cuda.max_memory_allocated()/1e9,3),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--exclude',nargs='+',choices=FAMILIES+('none',),
                    default=['blood','Strober','CD4','Hypoxia','HipSci','none'])
    main(ap.parse_args())
