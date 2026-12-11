"""Compare the native training objective with a quantile-supervised open-loop transition."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from src.world import trajectory as tr
from src.world.data import Archive
from src.world.training import TrainConfig

LEVELS = (.1, .3, .5, .7, .9)


def quantile(values, valid):
    levels = values.new_tensor(LEVELS)
    return torch.stack([torch.quantile(row[mask], levels, dim=0) for row, mask in zip(values, valid)])


def add_quantile_loss(panel, weight):
    original = tr._labels
    @torch.no_grad()
    def labels(world, target):
        label = original(world, target)
        label['quantiles'] = quantile(target['x'][:, :, panel], target['valid'])
        return label

    def objective(model, archive, paths, stats, config, device, rng, cache=None):
        if cache is None:
            raise ValueError('This matched training experiment requires cached frozen encodings.')
        total = 0.
        for step, rows in enumerate(np.stack(paths, axis=1)):
            if step == 0:
                state = cache.gather(cache.states, rows, device)
            schedule = archive.schedule_batch(rows, device)
            target = cache.gather(cache.labels, rows, device)
            kind = archive.source_kind if archive.data['step_index'][rows[0]] == 0 else 'pretreatment'
            state = tr.advance(model, state, schedule, kind)
            cells = model.world.decode(state['z'])
            mean = tr.masked_mean(cells, state['valid'])
            err = (mean - target['target_y']).masked_fill(~target['observed'], 0.)
            q = quantile(cells[:, :, panel], state['valid'])
            total = (total + err.square().sum(-1) / target['observed'].sum(-1)
                     + (model.world.state_mean(state)-target['target_z']).square().mean(-1)
                     + weight * (q - target['quantiles']).square().mean((1,2)))
        return total / len(paths[0])
    tr._labels, tr._batch_loss = labels, objective


def main():
    p = argparse.ArgumentParser()
    p.add_argument('edges');p.add_argument('parent');p.add_argument('baseline');p.add_argument('out',type=Path)
    args = p.parse_args();a = Archive(args.edges,'endpoint');d = a.data
    train = a.splits=='train'
    genes=np.flatnonzero((d['source_observed'][train]&d['target_observed'][train]).all(0))
    panel=np.sort(np.random.default_rng(406).choice(genes,32,replace=False))
    add_quantile_loss(panel,.5)
    new_ckpt=str(args.out/'quantiles.pt')
    config=TrainConfig(device='cuda',steps=300,batch=8,cap=64,eval_every=50)
    tr.fit_transition(args.edges,args.parent,new_ckpt,config,horizon=2,path_batching='cache')
    summary={}; arrays={'genes':panel}
    for mode, checkpoint in [('native',args.baseline),('quantile',new_ckpt)]:
        model,_,stats=tr.load_stepper(checkpoint,'cuda')
        for sp in ('val','test'):
            pairs=np.array([path[k:k+2] for path in tr.paths(a,sp) for k in range(len(path)-1)])
            pred=[]; truth=[]; anchored=[]; baseline=[]; diff=[]
            with torch.no_grad():
                for ids in np.array_split(pairs, max(1,len(pairs)//8)):
                    first,last=ids.T
                    batch=a.batch(first,stats,'cuda',cap=64)
                    state=model.world.initial_state(batch['source'])
                    def q(s):
                        return quantile(stats.inverse(model.world.decode(s['z']))[:,:,panel],s['valid']).transpose(1,2).flatten(1).cpu().numpy()
                    initial=q(state)
                    def obs(x,valid):return np.stack([np.quantile(v[m][:,panel],LEVELS,axis=0).T.ravel() for v,m in zip(x,valid)])
                    measured=obs(d['source_x'][first],d['source_valid'][first])
                    for rows in (first,last):
                        state=tr.advance(model,state,a.schedule_batch(rows,'cuda'),'pretreatment')
                    final=q(state)
                    target=obs(d['target_x'][last],d['target_valid'][last])
                    pred.extend(final);truth.extend(target);anchored.extend(measured+final-initial);baseline.extend(measured);diff.extend(final-initial)
            for name,v in [('raw',pred),('anchored',anchored),('initial',baseline)]:
                u=np.sqrt(np.mean((np.array(v)-truth)**2,axis=1))
                for study in np.unique(d['background_id']):
                    sel=d['background_id'][pairs[:,0]]==study; gr=a.groups[pairs[:,0]]
                    by={str(g):float(u[sel&(gr==g)].mean()) for g in np.unique(gr[sel])}
                    summary[f'{mode}/{sp}/{study}/{name}']={'mean':float(np.mean(list(by.values()))),'groups':by}
            arrays[mode+'_'+sp+'_q']=np.array(pred);arrays[mode+'_'+sp+'_anchored']=np.array(anchored)
            arrays[sp+'_truth']=np.array(truth);arrays[sp+'_pairs']=pairs
    np.savez_compressed(args.out/'native_predictions.npz',**arrays)
    (args.out/'native_summary.json').write_text(json.dumps(summary,indent=2))
    print({k:round(v['mean'],4) for k,v in summary.items() if '/test/' in k})

if __name__=='__main__': main()
