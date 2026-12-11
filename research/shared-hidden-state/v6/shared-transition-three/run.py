"""Three diagnostic rounds on group-held-out natural differentiation RNA."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / 'v5' / 'conditional-population-flow'))
import study as prior

base = prior.base
ALPHAS = (.01, .1, 1., 10.)
GAINS = (0., .25, .5, .75, 1.)


def state(cloud):
    mean = cloud.mean(1)
    centered = cloud - mean[:, None]
    cov = centered.transpose(0, 2, 1) @ centered / cloud.shape[1]
    i, j = np.triu_indices(cloud.shape[-1])
    return np.column_stack((mean, cov[:, i, j]))


def quantiles(cloud, dirs):
    return np.sort(cloud @ dirs, axis=1).reshape(len(cloud), -1)


def fit(x, target, alpha, separate=None):
    center = x.mean(0)
    scale = np.maximum(x.std(0), .05)
    train = (x - center) / scale
    offset = target.mean(0)

    def kernel(rows, stage):
        delta = ((rows-center)/scale)[:, None] - train
        values = np.exp(-np.square(delta).mean(2)/2)
        if separate is not None:
            values *= np.asarray(stage)[:, None] == separate
        return values

    weight = np.linalg.solve(kernel(x, separate) + alpha*np.eye(len(x)), target-offset)
    return lambda rows, stage=None: offset + kernel(rows, stage) @ weight


def scores(pred, target, groups):
    error = np.sqrt(np.square(pred-target).mean(1))
    by_group = {g: float(error[groups==g].mean()) for g in np.unique(groups)}
    return {'macro': float(np.mean(list(by_group.values()))), 'groups': by_group, 'n': len(groups)}


def first_windows(study, data, folder):
    x, t, names, split, groups = base.projection(study, data, folder)
    with np.load(folder/'projection.npz') as p:
        genes, center, axes = (p[key] for key in ('genes', 'center', 'axes'))
    bags = []
    for name in names:
        ids = np.flatnonzero(data['trajectory_id']==name)
        a = ids[np.argmin(data['step_index'][ids])]
        for side in ('source', 'target'):
            raw = data[side+'_x'][a][data[side+'_valid'][a]][:, genes]
            bags.append((raw-center) @ axes)
    return x, t, names, split, groups, bags


def round_one(x, t, split, groups, bags, dirs, rng):
    tr, va, te = (split==s for s in ('train','val','test'))
    truth = quantiles(x[:,2], dirs)
    a, m = state(x[:,0]), state(x[:,1])
    # Equal independent cell counts for history plus midpoint and midpoint alone.
    n = min(16, min(len(b) for b in bags)//2)
    h16, m16, m32 = [], [], []
    for h, mid in zip(bags[::2], bags[1::2]):
        h16.append(h[rng.choice(len(h), n, replace=False)])
        drawn = mid[rng.choice(len(mid), 2*n, replace=False)]
        m16.append(drawn[:n])
        m32.append(drawn)
    mh, hm, full = map(lambda z: state(np.array(z)), (h16, m16, m32))
    modes = {'schedule':t, 'history':np.c_[t,a], 'middle':np.c_[t,m],
             'both':np.c_[t,m,a], 'half_middle':np.c_[t,hm],
             'equal_cell_history':np.c_[t,hm,mh], 'equal_cell_middle':np.c_[t,full]}
    result = {'half_cell_count':n}
    for name, v in modes.items():
        choices = [(alpha, fit(v[tr], truth[tr], alpha)) for alpha in ALPHAS]
        alpha, model = min(choices,key=lambda q:scores(q[1](v[va]),truth[va],groups[va])['macro'])
        result[name] = scores(model(v[te]),truth[te],groups[te]) | {'alpha': alpha}
        if name not in ('middle','both'):
            continue
        tt, gg, xx = t[te], groups[te], v[te]
        perm = np.arange(len(xx))
        for group in np.unique(gg):
            for schedule in np.unique(tt[gg==group],axis=0):
                ids = np.flatnonzero((gg==group) & (tt==schedule).all(1))
                perm[ids] = np.roll(ids,1)
        valid = perm!=np.arange(len(xx))
        swapped = xx.copy()
        width = m.shape[1]
        columns = slice(3,3+width) if name=='middle' else slice(3+width,None)
        swapped[:,columns] = xx[perm,columns]
        if valid.any():
            result[name+'_swap'] = scores(model(swapped[valid]),truth[te][valid],gg[valid])
            result[name+'_matched'] = scores(model(xx[valid]),truth[te][valid],gg[valid])
    return result


def round_two(x, t, split, groups, dirs):
    tr, va, te = (split==s for s in ('train','val','test'))
    a, b = np.c_[t[:,0],t[:,1]], np.c_[t[:,0]+t[:,1],t[:,2]]
    x0, x1, x2 = (state(x[:,k]) for k in range(3))
    q1, q2 = quantiles(x[:,1],dirs), quantiles(x[:,2],dirs)
    n = tr.sum()
    inputs = np.r_[np.c_[a[tr],x0[tr]],np.c_[b[tr],x1[tr]]]
    target = np.r_[np.c_[x1[tr],q1[tr]],np.c_[x2[tr],q2[tr]]]
    result = {}
    for separate in (False,True):
        models = [(alpha,fit(inputs,target,alpha,np.repeat([0,1],n) if separate else None)) for alpha in ALPHAS]
        def predict(model, mask):
            first = model(np.c_[a[mask],x0[mask]],np.zeros(mask.sum()))
            restart = model(np.c_[b[mask],x1[mask]],np.ones(mask.sum()))
            open_loop = model(np.c_[b[mask],first[:,:x0.shape[1]]],np.ones(mask.sum()))
            return {key:scores(value[:,x0.shape[1]:],goal[mask],groups[mask])
                    for key,value,goal in [('first',first,q1),('restart',restart,q2),('open',open_loop,q2)]}
        alpha, model = min(models,key=lambda p:np.mean([v['macro'] for v in predict(p[1],va).values()]))
        result['separate' if separate else 'shared'] = predict(model,te) | {'alpha':alpha}
    return result


@torch.no_grad()
def round_three(x, t, split, groups, dirs, archive):
    va, te = (split==s for s in ('val','test'))
    noise = base.tensor(np.random.default_rng(602).normal(size=(1,base.N,base.D)))
    white = prior.whiten(base.tensor(np.random.default_rng(772).normal(size=(1,base.N,base.D))))
    a,b,_ = base.schedules(t)
    result = {}
    arrays = {}
    for seed in prior.SEEDS:
        model = prior.Field('covariance',white)
        model.load_state_dict(torch.load(archive/f'{seed}-covariance.pt',weights_only=True))
        def go(cloud,clock):
            return base.advance(model,cloud,clock,'noise',0,4,noise)
        mid = go(x[:,0],a)
        correction = x[:,1].mean(1,keepdim=True)-mid.mean(1,keepdim=True)
        variants = {str(g):go(mid+g*correction,b).numpy() for g in GAINS}
        variants['restart'] = go(x[:,1],b).numpy()
        with np.load(archive/f'{seed}-covariance.npz') as old:
            np.testing.assert_allclose(variants['0.0'][te],old['end'],atol=1e-6,rtol=0)
            np.testing.assert_allclose(variants['restart'][te],old['restart'],atol=1e-6,rtol=0)
        reference = quantiles(x[:,2].numpy(),dirs)
        def evaluate(mask):
            return {key:scores(quantiles(y[mask],dirs),reference[mask],groups[mask]) for key,y in variants.items()}
        validation = evaluate(va)
        gain = min(map(str,GAINS),key=lambda key:validation[key]['macro'])
        test = evaluate(te)
        result[str(seed)] = {'chosen_gain':gain,'validation':validation,'test':test}
        arrays.update({f'{seed}_{key}': y[te] for key,y in variants.items()})
    return result, arrays


def main(data_path, archive, out):
    torch.set_num_threads(2)
    base.DEVICE=torch.device('cpu')
    keys = ('source_x','target_x','source_observed','target_observed','source_valid','target_valid',
            'split','source_id','target_id','group_id','trajectory_id','step_index',
            'source_time_hours','elapsed_hours','background_id','source_canonical_donor_id')
    with np.load(data_path) as data:
        dataset = {key:data[key] for key in keys}
    for unit in ('source_canonical_donor_id','group_id','trajectory_id'):
        for label in np.unique(dataset[unit]):
            assert len(set(dataset['split'][dataset[unit]==label])) == 1
    result = {}
    dirs = prior.directions(604,64).numpy().astype(float)
    for cohort in ('Cuomo','Jerber'):
        folder = out/cohort
        folder.mkdir(parents=True,exist_ok=True)
        x,t,names,roles,groups,bags = first_windows(cohort,dataset,folder)
        with np.load(archive/cohort/'truth.npz') as truth:
            np.testing.assert_array_equal(names[roles=='test'],truth['names'])
            np.testing.assert_allclose(x[roles=='test'],truth['clouds'],atol=1e-6,rtol=0)
        first = round_one(x.numpy(),t.numpy(),roles,groups,bags,dirs,np.random.default_rng(5413))
        first['resampling'] = []
        for seed in range(5414, 5422):
            repeated = round_one(x.numpy(),t.numpy(),roles,groups,bags,dirs,np.random.default_rng(seed))
            first['resampling'].append({key:repeated[key] for key in ('half_middle','equal_cell_history','equal_cell_middle')})
        second = round_two(x.numpy(),t.numpy(),roles,groups,dirs)
        third, arrays = round_three(x,t,roles,groups,dirs,archive/cohort)
        result[cohort] = {'state_information':first,'sharing':second,'update':third}
        te = roles=='test'
        np.savez_compressed(folder/'update_predictions.npz',target=x[te,2],dirs=dirs,groups=groups[te],**arrays)
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('data','archive','out'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    main(args.data,args.archive,args.out)
