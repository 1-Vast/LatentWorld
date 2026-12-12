"""K uses the J registry and labels, with endpoint covariance summaries for direct models."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from channel import Channel,KINDS
from compact import projection
from family_tasks import HORIZONS
from fit_bounded import subset
from fit_conditional import schedule
from panels import load
from pooled import core_arrays,loss
from pooled_tasks import build
from sources import sha,write
from training import SEEDS
from trust import Candidates


def augment(data):
    """Recover only the direct covariance summaries omitted by J's scalar direct model."""
    indices = json.loads(Path('family_cache/indices.json').read_text())
    inputs,_,basis = projection()
    matrices,packed = {},{}
    counter = Counter()
    for h,row in data.items():
        size = row[5].shape
        packed[h] = np.zeros((*size[:2],9,size[3]),np.float32)
    for name,j,h,small,i,tr,cols in indices:
        pos = counter[h]
        counter[h]+=1
        if pos>=len(packed[h]):
            continue
        if (name,j) not in matrices:
            p = load(name)[j]
            axis = {v:k for k,v in enumerate(p.genes)}
            matrices[name,j] = (p.x,p.x[:,:,[axis[k] for k in inputs]]@basis)
        raw = matrices[name,j][small][np.r_[tr,i]][:,cols]
        centered = raw-raw[:-1].mean(0)
        width = raw.shape[-1]
        np.testing.assert_allclose(data[h][0][pos,:width].cpu().numpy(),centered[-1,0],atol=1.e-6)
        x = centered[:-1]
        for t in range(h):
            fit = Candidates(x[:,0],x[:,t+1],None)
            packed[h][pos,t,:,:width] = core_arrays(fit)[0]
    for h,row in data.items():
        assert counter[h]>=len(packed[h])
        direct = torch.cat((row[5],torch.from_numpy(packed[h]).cuda()),2)
        data[h] = (*row[:5],direct,row[6])


def fit(data,jobs,seed,kind,out):
    torch.manual_seed(seed)
    model = Channel().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.003,foreach=False)
    metrics = []
    for h,idx in jobs:
        src = data[h]
        batch = subset((*src[:6],()) if kind=='direct' else (*src[:5],(),src[6]),idx)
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
    ledger = json.loads(Path('evidence',f'channel_{exclude}.json').read_text())
    models = []
    for seed in SEEDS:
        path = Path('channel_fits',f'{exclude}_{kind}_{seed}.pt')
        assert sha(path)==ledger[path.name]['weights']
        m = Channel()
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        models.append(m.double().eval())
    return models


def main(smoke):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    data,inventory,lengths = build(smoke)
    augment(data)
    print('cache seconds',round(time.monotonic()-start,3),flush=True)
    root = Path('channel_pilot' if smoke else 'channel_fits')
    root.mkdir(exist_ok=True)
    write(Path('evidence',root.name+'_tasks.json'),lengths)
    for exclude in (['blood'] if smoke else ['blood','Strober','CD4','Hypoxia','HipSci','none']):
        ledger = Path('evidence')/('channel_'+('pilot_' if smoke else '')+exclude+'.json')
        log = json.loads(ledger.read_text()) if ledger.exists() else {}
        for seed in (SEEDS[:1] if smoke else SEEDS):
            if smoke:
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
    main(ap.parse_args().smoke)
