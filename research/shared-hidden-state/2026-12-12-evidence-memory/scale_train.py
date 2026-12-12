"""Run the released 1A and staged downstream fits with an explicit budget."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scale_archive import BASE,SMALL,LARGE,SEEDS
from sources import sha,write
from src.world.config import WorldConfig
from src.world.training import TrainConfig,pretrain,fit_endpoint,read
from src.world.trajectory import fit_transition


STORE=Path('scale_fits')
TASKS=[(name,seed) for seed in SEEDS for name in ('small','atlas')]


def representation(name,seed,short=False):
    folder=STORE/('smoke' if short else f'{name}_{seed}')
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'representation.pt'
    note=folder/'representation.json'
    if note.exists():
        assert sha(file)==json.loads(note.read_text())['weights']
        return
    model=WorldConfig.small(64,**json.loads((BASE/'production/config.json').read_text()))
    config=TrainConfig(steps=32 if short else 8192,lr=.001,batch=64,cap=16,device='cuda',
                       eval_every=16 if short else 512,seed=seed)
    data=SMALL if name=='small' else LARGE
    start=time.monotonic()
    result=pretrain(data,file,config,world_config=model)
    payload=read(file)
    n=128 if name=='small' else json.loads(Path('evidence/scale_archive.json').read_text())['bags']
    rng=np.random.default_rng(seed)
    visited=np.zeros(n,int)
    for i in range(config.steps):
        # The production sampler has no spatial strata. cap equals the bag length.
        visited[rng.choice(n,config.batch,replace=False)]+=1
    assert visited.sum()==config.steps*64 and result[-1]['step']==config.steps
    assert payload['parameters']['total']==105136
    line=dict(regime=name,seed=seed,training_bags=n,unique_cells=int(np.count_nonzero(visited))*16,
              visits=int(visited.sum())*16,max_visits=int(visited.max()),parameters=payload['parameters'],
              train=payload['train_config'],val=[r['val'] for r in result],weights=sha(file),
              data=payload['archive_hash'],source=sha(__file__),torch=str(torch.__version__))
    write(note,line)
    print(name,seed,config.steps,round(time.monotonic()-start,2),min(line['val']),line['unique_cells'],flush=True)


def downstream(name,seed):
    folder=STORE/f'{name}_{seed}'
    first=folder/'representation.pt'
    assert sha(first)==json.loads((folder/'representation.json').read_text())['weights']
    natural=folder/'natural.pt'
    common=dict(seed=seed,device='cpu')
    history={}
    history['natural']=fit_transition(BASE/'production/inputs/edges.npz',first,natural,
              TrainConfig(steps=120,cap=16,batch=8,eval_every=20,lr=.001,**common),horizon=2)
    for mode in ['inherit','reset']:
        end=folder/f'{mode}_a.pt'
        history[mode+'_a']=fit_endpoint(BASE/'drug/wells.npz',natural,end,TrainConfig(steps=72,
              cap=10,batch=8,lr=.001,eval_every=24,flow_steps=3,**common),transfer=mode)
        history[mode+'_b']=fit_transition(BASE/'drug/chains.npz',end,folder/f'{mode}_b.pt',
              TrainConfig(steps=24,batch=3,cap=10,lr=.0005,eval_every=8,flow_steps=3,**common),horizon=2)
    write(folder/'downstream.json',dict(history=history,weights={p.name:sha(p) for p in sorted(folder.glob('*.pt'))}))
    print('closed',name,seed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pretrain','downstream'])
    parser.add_argument('tasks',type=int,nargs='*')
    args=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if args.stage=='smoke':
        representation('small',61,True)
    else:
        for j in args.tasks:
            (representation if args.stage=='pretrain' else downstream)(*TASKS[j])
