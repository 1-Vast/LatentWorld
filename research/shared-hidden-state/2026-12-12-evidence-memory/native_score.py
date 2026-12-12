"""Read the actual frozen Tabula encoder and compare blind two-edge rollouts."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from src.world.data import Archive
from src.world.trajectory import load_stepper,advance
from src.world.paired import PairedPopulationTransition
from compact import ridge
from evaluate_g import seal,latent_controls
from fit_conditional import read
from forecast_g import walk
from native_fit import EDGES,OUTPUT,SEEDS
from panels import load
from score import main as score
from sources import TRAIN,sha,write


@torch.inference_mode()
def native(archive,models,stats,p,cols,te,tr,index):
    ids = np.r_[tr,te]
    rows = [np.array([index[p.unit[k],p.time[k,j]] for k in ids]) for j in cols[:-1]]
    for a,b in zip(rows,rows[1:]):
        np.testing.assert_array_equal(archive.data['target_id'][a],archive.data['source_id'][b])
    np.testing.assert_array_equal(archive.data['source_canonical_donor_id'][rows[0]],p.who[ids])
    start = archive.batch(rows[0],stats,'cpu')['source']
    initial = models[0].world.population_state(start)
    predictions = []
    for model in models:
        state = model.world.initial_state(start)
        torch.testing.assert_close(initial,model.world.state_mean(state),atol=0.,rtol=0.)
        path = []
        for r in rows:
            schedule = archive.schedule_batch(r,'cpu')
            state = advance(model,state,schedule,archive.source_kind)
            path.append(model.world.state_mean(state).numpy())
        predictions.append(np.stack(path,1))
    # Query endpoints are encoded for scoring only after the official blind call.
    labels = [initial.numpy()]
    for r in rows:
        target = archive.batch(r,stats,'cpu')['target']
        labels.append(models[0].world.population_state(target).numpy())
    return np.stack(labels,1).astype(float),np.stack(predictions,2).astype(float)


def predict(z,y,base,dt,n,controller,nets):
    train = z[:n]
    refs,mu = train.mean(0),y[:n].mean(0)
    centered = train-refs
    scales = np.sqrt(np.mean(centered**2,axis=(0,2))).clip(min=1.e-8)
    q = z[n:,0]-refs[0]
    raw = base.mean(2)
    output = dict(program=raw[n:],program_centered=raw[n:]-raw[:n].mean(0)+refs[1:])
    reader = ridge(centered,y[:n]-mu)
    names = [f'population_{i}' for i in range(q.shape[1])]
    config = dict(feature_names=names)
    elapsed = dt[:n].mean(0)
    first = controller.fit_edge(train[:,0],train[:,1],elapsed_hours=elapsed[0],**config)
    second = controller.fit_edge(train[:,1],train[:,2],elapsed_hours=elapsed[1],**config)
    state = controller.initial_state(z[n:,0],first,**config)
    states = []
    for edge in (first,second):
        state = controller.step(state,edge)
        states.append(state)
    output['memory'] = np.stack([controller.readout(t).numpy() for t in states],1)
    frozen = []
    for net in nets:
        edges = [net.edge(train[:,i],train[:,i+1],elapsed[i],scales[i],scales[i+1]) for i in range(2)]
        frozen.append(np.stack([v for v,_ in walk(q/scales[0],edges,'memoryless')],1))
    output['collapsed'] = np.mean(frozen,0)*scales[None,1:,None]+refs[1:]
    np.testing.assert_allclose(output['memory'][:,0],output['collapsed'][:,0],rtol=1e-8,atol=1e-8)
    for j in (1,2):
        short = latent_controls(centered[:,:j+1],elapsed[:j],q)
        for name,value in short.items():
            if j==1:
                output[name] = np.empty_like(output['memory'])
            output[name][:,j-1] = value+refs[j]
    rna = {k:(v-refs[1:])@reader+mu[1:] for k,v in output.items()}
    rna['direct_rna'] = np.stack([q@ridge(centered[:,0],y[:n,j]-mu[j])+mu[j] for j in [1,2]],1)
    trajectory = np.stack([[s[k].transpose(0,1).numpy() for k in ['visible','history']] for s in states],1)
    return output,rna,dict(trajectory=trajectory.transpose(2,1,0,3,4),reader=reader[None],
                           mean=refs[None],scale=scales[None],rna_mean=mu[None])


def run():
    torch.set_num_threads(1)
    a = Archive(EDGES,'endpoint')
    index = {(u,t):j for j,(u,t) in enumerate(zip(a.data['trajectory_id'],a.data['source_time_hours']))}
    assert len(index)==a.n
    models = []
    for seed in SEEDS:
        model,payload,stats = load_stepper(str(OUTPUT/f'release_{seed}.pt'))
        assert payload['archive_hash']==sha(EDGES)
        models.append(model.requires_grad_(False).eval())
    ctrl = PairedPopulationTransition.load('models/population_HipSci.pt')
    nets = read('HipSci','curriculum')
    record = {}
    for role in ['dev','test']:
        dirs = [Path('studies')/(tag+role) for tag in ('world','native')]
        for d in dirs:
            d.mkdir(exist_ok=False)
        for name in TRAIN:
            p = load(name)[0]
            path = Path('arrays')/role/f'{name}-0-paired.npz'
            cfgs = json.loads(path.with_suffix('.json').read_text())
            with np.load(path) as src:
                info = {key:src[key] for key in ('group','unit','row','task')}
            bins = [defaultdict(list),defaultdict(list)]
            for j,cfg in enumerate(cfgs):
                te = info['row'][info['task']==j]
                tr = np.asarray(cfg['supports'][0])
                cols = cfg['cols']
                assert not set(p.block[te]) & set(p.block[tr])
                assert np.all(p.split[tr]=='train')
                z,base = native(a,models,stats,p,cols,te,tr,index)
                order = np.r_[tr,te]
                y = p.x[order][:,cols]
                dt = np.diff(p.time[order][:,cols],axis=1)
                latent,rna,extra = predict(z,y,base,dt,len(tr),ctrl,nets)
                for out,targets,forecasts in zip(bins,(z,y),(latent,rna)):
                    out['truth'].append(targets[len(tr):,1:])
                    for k,v in forecasts.items():
                        assert np.isfinite(v).all()
                        out['y_'+k].append(v)
                for key,v in extra.items():
                    bins[0][key].append(v)
                bins[0]['program_by_seed'].append(base[len(tr):])
            record[name+'/'+role] = dict(axes=z.shape[2],queries=len(info['row']),tasks=len(cfgs))
            for folder,values in zip(dirs,bins):
                full = {k:np.concatenate(v) for k,v in values.items()}
                for t,kind in enumerate(('midpoint','paired')):
                    rem = {k:v[:,t] for k,v in full.items() if k.startswith('y_')}
                    if t:
                        rem.update({k:v for k,v in full.items() if not k.startswith('y_')})
                    np.savez(folder/f'{name}-0-{kind}.npz',**info,**rem,truth_mid=full['truth'][:,0],
                             mid=full['y_memory'][:,0],base_mid=full['y_stage'][:,0],target=full['truth'][:,t])
        for d in dirs:
            seal(d)
            score(d,d.name)
    write('evidence/native.json',record)


if __name__=='__main__':
    run()
