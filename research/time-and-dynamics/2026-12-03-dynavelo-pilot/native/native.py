"""Native-step ablations on measured Jerber population histories."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    sys.path.insert(0, str(args.core.resolve()))
    from src.world.data import Archive
    from src.world.trajectory import load_stepper, paths

    device = args.device
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    world_model, checkpoint, stats = load_stepper(args.checkpoint, device)
    assert checkpoint['archive_hash'] == fingerprint(args.data)
    net = world_model.world
    net.eval().requires_grad_(False)
    arc = Archive(args.data, 'endpoint')
    d = arc.data
    assert not d['event'].any() and not d['active'].any()
    assert all(d[k].all() for k in ('source_valid','target_valid','source_observed','target_observed'))
    splits = {}
    with torch.no_grad():
        for role in ('train','val','test'):
            pairs = np.asarray(paths(arc, role))
            a,b = pairs.T
            assert np.array_equal(d['target_id'][a], d['source_id'][b])
            assert np.array_equal(d['target_x'][a], d['source_x'][b])
            assert (d['elapsed_hours'][a] == 456).all() and (d['elapsed_hours'][b] == 528).all()
            left, right = [arc.batch(rows, stats, device) for rows in (a,b)]
            splits[role] = dict(initial=net.initial_state(left['source']), middle=net.initial_state(right['source']),
                x=left['source']['x'].mean(1), m=right['source']['x'].mean(1),
                y=right['target']['x'].mean(1), action=world_model.action(left['condition']),
                group=d['group_id'][a], ids=d['trajectory_id'][a])
    assert sum(len(set(s['group'])) for s in splits.values()) == len(set(np.concatenate([s['group'] for s in splits.values()])))

    trainable = []
    for name, p in net.transition.named_parameters():
        if name.startswith('drift_') or name == 'protocol_weights':
            p.requires_grad_(True)
            trainable.append(p)
    start = {k:v.detach().clone() for k,v in net.transition.state_dict().items()}

    def read(state):
        return net.decode(state['z']).mean(1)

    def move(state, action, hours):
        count = len(action)
        return net.step(state, action, action, elapsed_hours=action.new_full((count,),hours),
                        event=torch.zeros(count,dtype=torch.long,device=device))

    def forecast(state, action):
        mid = move(state, action, 456)
        return mid, (read(mid),read(move(mid, action, 528)),read(move(state, action, 984)))

    def subset(state, i):
        return {k:v[i] for k,v in state.items()}

    def array(value):
        return value.detach().cpu().numpy().astype(float)

    def average(scores, groups):
        return float(np.mean([scores[groups==g].mean() for g in np.unique(groups)]))

    def rmse_rows(x,y):
        return np.mean((x-y)**2, axis=1)**0.5

    H = splits['test']
    held = H['group']
    x,m,y = (array(H[k]) for k in ('x','m','y'))
    r0 = array(read(H['initial']))
    full = dict(groups=held, paths=H['ids'], origin=x, midpoint=m, endpoint=y, decoded_origin=r0)
    results = {}

    @torch.no_grad()
    def score(label):
        z1, raw = forecast(H['initial'],H['action'])
        p1,p2,pd = map(array,raw)
        measured = array(read(move(H['middle'],H['action'],528)))
        wrong = []
        drift = (z1['z']-H['initial']['z']).mean(1)
        for i,g in enumerate(held):
            peers = np.flatnonzero(held != g)
            state = {k:v[i:i+1].expand(len(peers), *v.shape[1:]) for k,v in z1.items()}
            state['z'] = z1['z'][i:i+1] + (drift[peers]-drift[i])[:,None,:]
            responses = array(read(move(state,H['action'][peers],528)))
            wrong.append(rmse_rows(responses,y[i]))
        wrong = np.stack(wrong)  # one evaluation row per held donor on this panel
        delta, true = p2-r0, y-x
        norms = lambda a: np.linalg.norm(a, axis=1)
        stats_by = dict(mid_rmse=rmse_rows(p1,m),open_rmse=rmse_rows(p2,y),direct_rmse=rmse_rows(pd,y),
            anchored_rmse=rmse_rows(x+delta,y),change_cos=(delta*true).sum(1)/(norms(delta)*norms(true)).clip(1e-12),
            change_norm_ratio=norms(delta)/norms(true).clip(1e-12),composition_rmse=rmse_rows(p2,pd),
            measured_restart=rmse_rows(measured,y),swap_first=wrong.mean(1))
        results[label]={k:average(v,held) for k,v in stats_by.items()}
        for name,val in (('mid',p1),('open',p2),('direct',pd),('restart',measured),('swap_errors',wrong)):
            full[label+'_'+name]=val
        return stats_by

    tr = splits['train']
    groups = np.unique(tr['group'])
    rows = {g:np.flatnonzero(tr['group']==g) for g in groups}
    score('frozen')
    budget = 80
    for seed in (11,29,47):
        rng = np.random.default_rng(seed)
        schedule = [np.array([rng.choice(rows[g]) for g in rng.choice(groups,32,replace=False)]) for _ in range(budget)]
        for displacement, agreement in ((False,False),(True,False),(False,True),(True,True)):
            tag = f'd{int(displacement)}c{int(agreement)}_{seed}'
            net.transition.load_state_dict(start)
            optimizer=torch.optim.Adam(trainable, lr=0.001)
            for i in schedule:
                st = subset(tr['initial'],i)
                _, pred = forecast(st, tr['action'][i])
                targets = (tr['m'][i],tr['y'][i],tr['y'][i])
                mse = torch.nn.functional.mse_loss
                loss = sum(mse(p,v) for p,v in zip(pred,targets))/3
                if displacement:
                    offset = read(st)-tr['x'][i]
                    loss = (loss+sum(mse(p-offset,v) for p,v in zip(pred,targets))/3)/2
                if agreement:
                    loss = loss+0.25*mse(pred[1],pred[2])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            score(tag)
            torch.save(net.transition.state_dict(),args.out/(tag+'.pt'))

    # Each donor has equal training weight. Choose penalty on validation endpoints only.
    def xy(role):
        return (array(splits[role]['x']),array(splits[role]['y']),splits[role]['group'])
    tx,ty,tg = xy('train')
    vx,vy,vg = xy('val')
    w = np.array([1/len(rows[g]) for g in tg])
    w /= w.sum()
    xm,ym = w@tx,w@ty
    A = (tx-xm).T@(w[:,None]*(tx-xm))
    B = (tx-xm).T@(w[:,None]*(ty-ym))
    fits = {}
    for alpha in (0.001,0.01,0.1,1,10):
        fit = np.linalg.solve(A+alpha*np.trace(A)/len(A)*np.eye(len(A)),B)
        fits[alpha]=(average(rmse_rows((vx-xm)@fit+ym,vy),vg),fit)
    alpha = min(fits,key=lambda a:fits[a][0])
    full['ridge']=(x-xm)@fits[alpha][1]+ym
    full['training_mean']=np.broadcast_to(ym,y.shape)
    summary=dict(scores=results, independent_units={k:len(set(v['group'])) for k,v in splits.items()},
        ridge_alpha=alpha, baseline_rmse={k:average(rmse_rows(full[k],y),held) for k in ('ridge','training_mean')},
        input_sha256=fingerprint(args.data), checkpoint_sha256=fingerprint(args.checkpoint),
        common_seconds_per_day=86400, device=device, torch=str(torch.__version__),steps=budget,
        parameter_count=sum(p.numel() for p in trainable), seeds=[11,29,47])
    np.savez_compressed(args.out/'forecasts.npz',**full)
    (args.out/'metrics.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for name in ('core','data','checkpoint','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args)
