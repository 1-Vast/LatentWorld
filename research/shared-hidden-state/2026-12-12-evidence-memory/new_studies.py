"""One frozen evaluation pass. Separate the longer cross-wave schedule."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from compact import projection
from evaluate_g import seal,save_case
from forecast_g import load_fit
from holdout import STUDIES,CHRONIC,PANELS,panels
from panels import split_support
from release_controls import predict_release
from score import main as score
from sources import sha,write
from study_controls import reference_controls

SCHEDULES = {'paired':(2,1),'disjoint':(2,1),'long3':(3,1),'long4':(4,1),
             'long5':(5,1),'stride2':(2,2)}


def tasks(p,variant):
    cfgs,rows = [],[]
    for fold,cols,tr,te in p.tasks('transfer',*SCHEDULES[variant]):
        for flip in range(2 if variant=='disjoint' else 1):
            supports = split_support(p,tr,flip) if variant=='disjoint' else [tr]*(len(cols)-1)
            assert all(len(t)>=2 and not set(p.who[te])&set(p.who[t]) for t in supports)
            rows.append(te)
            cfgs.append(dict(fold=fold,cols=cols.tolist(),supports=[t.tolist() for t in supports]))
    if not rows:
        return [],{}
    ids = np.concatenate(rows)
    return cfgs,dict(row=ids,task=np.repeat(np.arange(len(cfgs)),list(map(len,rows))),
                     unit=p.who[ids],group=p.who[ids])


def release(p,cfgs,info,models,stem,out,weights):
    predictions,states = defaultdict(list),defaultdict(list)
    for j,cfg in enumerate(cfgs):
        te = info['row'][info['task']==j]
        tr,cols = np.asarray(cfg['supports'][0]),cfg['cols']
        hat,paths,_ = predict_release(p.x[tr][:,cols],p.time[tr][:,cols],p.x[te,cols[0]],
            p.time[te][:,cols],p.genes,models['curriculum'],weights/f'{stem}-{j}.pt',stem)
        for key,val in hat.items():
            predictions['y_'+key].append(val)
        for key,val in paths.items():
            states[key].append(val)
        states['target'].append(p.x[te,cols[-1]])
        states['truth_mid'].append(p.x[te,cols[1]])
    data = {k:np.concatenate(v) for k,v in states.items()}
    for step,variant in [(0,'midpoint'),(1,'paired')]:
        y = {k:np.concatenate(v)[:,step] for k,v in predictions.items()}
        local = data.copy()
        if step==0:
            local['target'] = local['truth_mid']
        np.savez(out/(stem.removesuffix('paired')+variant+'.npz'),**info,**local,**y,
                 mid=np.concatenate(predictions['y_memory'])[:,0],
                 base_mid=np.concatenate(predictions['y_release'])[:,0])


def run():
    torch.set_num_threads(1)
    for s in STUDIES:
        entry = json.loads(Path('evidence',s+'_intake.json').read_text())
        assert sha(PANELS/(s+'.npz'))==entry['archive']
    models,compare = load_fit('none'),reference_controls()
    root = Path('studies')
    wide,clock,latent,held,rc = [root/k for k in ('new','clock','newl','newh','newrc')]
    weights = Path('release_fits/new')
    for folder in (wide,clock,latent,held,rc,weights):
        folder.mkdir(exist_ok=False,parents=True)
    summary = {}
    for name in (*STUDIES,CHRONIC):
        for series,p in enumerate(panels(name)):
            for variant in SCHEDULES:
                cfgs,info = tasks(p,variant)
                if not cfgs:
                    continue
                stem = f'{name}-{series}-{variant}'
                save_case(p,cfgs,dict(**info,controls=compare),stem,models,
                          [clock if name==CHRONIC else wide],False,'new',old=False)
                summary[stem] = dict(tasks=len(cfgs),rows=len(info['row']),units=len(set(info['unit'])))
                if variant=='paired' and name!=CHRONIC:
                    release(p,cfgs,info,models,stem,rc,weights)
                    if name==STUDIES[0]:
                        full = next(panels(name,all_features=True))
                        save_case(full,cfgs,info,stem,models,[latent,held],True,'newl',projection(),old=False)
    write('evidence/new_coverage.json',summary)
    for folder in (wide,clock,latent,held,rc,weights):
        seal(folder)
    for folder in (wide,clock,latent,held,rc):
        score(folder,folder.name)


if __name__=='__main__':
    run()
