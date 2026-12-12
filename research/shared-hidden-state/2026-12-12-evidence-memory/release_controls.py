"""Paired two-step RNA forecasts on a single fitted release encoder and decoder."""
import argparse
from collections import defaultdict
from inspect import getfile
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import torch

from src.world.compact import CompactPopulationPredictor
from src.world.physical_time import PhysicalTimeTransition

from compact import ridge
from family_tasks import family
from fit_conditional import read
from panels import load
from score import verify
from sources import INPUTS, sha, write
from training import SEEDS


def simple_paths(z, q, train_dt, query_dt):
    """Centered coordinates. Fit each parameter exclusively on the reference triples."""
    shared = ridge(z[:,:2], z[:,1:])
    first = q @ ridge(z[:,0], z[:,1])
    rates = []
    dt = train_dt/train_dt.mean()
    for u in range(z.shape[-1]):
        def loss(k):
            return np.mean((z[:,:2,u]*np.exp(-k*dt)-z[:,1:,u])**2)
        opt = minimize_scalar(loss, bounds=(0.,16.), method='bounded')
        assert opt.success
        rates.append(min((0., opt.x, 16.), key=loss))
    elapsed = np.cumsum(query_dt, axis=1)/train_dt.mean()
    return dict(decay=q[:,None]*np.exp(-elapsed[:,:,None]*np.array(rates)),
                direct_latent=np.stack([first,q@ridge(z[:,0],z[:,2])],1),
                local_ridge=np.stack([first,first@ridge(z[:,1],z[:,2])],1),
                shared_ridge=np.stack([q@shared,q@shared@shared],1),
                latent_persist=np.repeat(q[:,None],2,axis=1),
                latent_mean=np.zeros((len(q),2,q.shape[1])))


@torch.no_grad()
def frozen_paths(model, train, train_dt, initial, query_dt, nets):
    """Read raw support and initial RNA through exactly the same frozen release weights."""
    x = torch.as_tensor(initial, dtype=torch.float32)
    y = torch.as_tensor(train, dtype=torch.float32)
    release = model.predict(x, query_dt).numpy()
    mean_clock = model.predict(x, train_dt.mean(0)).numpy()
    initial_z = model.encode(x,0)
    cut = model.step(initial_z,torch.as_tensor(query_dt[:,0],dtype=torch.float32))
    torch.testing.assert_close(model.decode(cut,1),torch.from_numpy(release[:,0]))
    support = np.stack([model.encode(y[:,i],i).numpy() for i in range(3)],1).astype(float)
    mean = support.mean(0)
    centered = support-mean
    scale = np.maximum(np.sqrt(np.mean(centered**2,axis=(0,2))),1e-8)
    q = initial_z.numpy().astype(float)-mean[0]

    def decode(z):
        return np.stack([model.decode(torch.as_tensor(z[:,i],dtype=torch.float32),i+1).numpy()
                         for i in range(2)],1).astype(float)

    pred = dict(release=release.astype(float),release_mean_clock=mean_clock.astype(float))
    for key,v in simple_paths(centered,q,train_dt,query_dt).items():
        pred[key] = decode(v+mean[1:])
    normalized = simple_paths(centered/scale[None,:,None],q/scale[0],train_dt,query_dt)
    for key in ('decay','shared_ridge','latent_persist'):
        pred['scaled_'+key] = decode(normalized[key]*scale[None,1:,None]+mean[1:])
    # Seed trajectories stay separate through both transitions and the frozen readout.
    active, collapsed, paths, parameters = [],[],[],[]
    for net in nets:
        v = q/scale[0]
        h = np.zeros_like(v)
        local = v
        states, plain, params = [],[],[]
        for i in range(2):
            edge = net.edge(support[:,i],support[:,i+1],float(train_dt[:,i].mean()),
                            scale[i],scale[i+1],kind='curriculum')
            params.append((edge.r,edge.alpha,edge.penalty))
            v,h = edge.step((v,h),edge.alpha)
            local = edge.step((local,np.zeros_like(local)),0.)[0]
            states.append(np.stack((v,h),1))
            plain.append(local)
        path = np.stack(states,1)
        np.testing.assert_array_equal(path[:,0,0],plain[0])
        paths.append(path)
        parameters.append(params)
        active.append(decode(path[:,:,0]*scale[None,1:,None]+mean[1:]))
        collapsed.append(decode(np.stack(plain,1)*scale[None,1:,None]+mean[1:]))
    pred.update(memory=np.mean(active,0),collapsed=np.mean(collapsed,0))
    saved = dict(trajectory=np.stack(paths,3),release_cut=cut.numpy(),encoded_initial=initial_z.numpy())
    calibration = dict(latent_mean=mean,latent_scale=scale,edge_parameters=np.array(parameters))
    return pred,saved,calibration


def predict_release(train, train_hours, initial, query_hours, features, nets, checkpoint, condition):
    """One complete training panel [n,3,d] and query origins [m,d] with known schedules.

    Both hour arrays contain the three observation times per row. Only the caller
    handles held outcomes. Returns blind two-horizon RNA, per-query states and fit metadata.
    """
    names = tuple(map(str,features))
    train,initial = np.asarray(train,float),np.asarray(initial,float)
    t,u = np.asarray(train_hours,float),np.asarray(query_hours,float)
    assert train.shape==(len(t),3,len(names)) and initial.shape==(len(u),len(names))
    assert t.shape==(len(train),3) and u.shape==(len(initial),3) and len(nets)>0
    dt,query_dt = np.diff(t,axis=1),np.diff(u,axis=1)
    assert (dt>0).all() and (query_dt>0).all()
    checkpoint = Path(checkpoint)
    with torch.enable_grad():
        model = CompactPopulationPredictor.fit(torch.as_tensor(train,dtype=torch.float32,device='cpu'),
                    dt,feature_names=names,rank=8,steps=100,seed=19)
    model.save(checkpoint)
    restored = CompactPopulationPredictor.load(checkpoint).requires_grad_(False)
    assert restored.features==names
    pred,saved,calibration = frozen_paths(restored,train,dt,initial,query_dt,nets)
    np.testing.assert_array_equal(pred['release'],model.predict(initial,query_dt).numpy())
    pred['stage'] = np.broadcast_to(train.mean(0)[1:],pred['memory'].shape)
    pred['persist'] = initial[:,None]+train.mean(0)[1:]-train.mean(0)[0]
    assert all(np.isfinite(v).all() for v in pred.values())
    # A single measured clock is required by PhysicalTimeTransition.fit. Never round or pool clocks.
    physical = np.full_like(pred['memory'],np.nan)
    if np.all(t==t[0]) and np.all(u==t[0]):
        clock = PhysicalTimeTransition.fit(train,t[0],feature_names=names,condition_id=condition,rank=8)
        clock.save(checkpoint.with_suffix('.clock.pt'))
        start = clock.initial_state(initial,feature_names=names,condition_id=condition,start_hours=t[0,0])
        physical,times = clock.rollout(start,query_dt)
        assert np.isfinite(physical).all()
        np.testing.assert_allclose(times,u[:,1:],atol=1e-9,rtol=1e-12)
    pred['physical'] = physical
    return pred,saved,calibration


def evaluate_file(path,p,role,nets,weights,out):
    configs = json.loads(path.with_suffix('.json').read_text())
    with np.load(path,allow_pickle=False) as z:
        meta = {k:z[k] for k in ('task','row','unit','group','block','hours','window')}
    forecasts,states,calibration = defaultdict(list),defaultdict(list),defaultdict(list)
    cursor = 0
    skipped = []
    block = p.block
    for j,(cfg,(fold,cols,tr,te)) in enumerate(zip(configs,p.tasks(role),strict=True)):
        assert cfg['fold']==fold and cfg['cols']==cols.tolist() and cfg['supports']==[tr.tolist()]*2
        assert not set(block[tr]) & set(block[te]) and not set(p.who[tr]) & set(p.who[te])
        loc = slice(cursor,cursor+len(te))
        np.testing.assert_array_equal(meta['row'][loc],te)
        np.testing.assert_array_equal(meta['unit'][loc],p.who[te])
        assert (meta['task'][loc]==j).all()
        cursor += len(te)
        pred,saved,params = predict_release(p.x[tr][:,cols],p.time[tr][:,cols],p.x[te,cols[0]],
            p.time[te][:,cols],p.genes,nets,weights/f'{path.stem}-{j}.pt',path.stem)
        if np.isnan(pred['physical']).all():
            skipped.append(j)
        for key,val in pred.items():
            forecasts[key].append(val)
        for key,val in saved.items():
            states[key].append(val)
        for key,val in params.items():
            calibration[key].append(val)
    assert cursor==len(meta['task']) and cursor
    pred = {k:np.concatenate(v) for k,v in forecasts.items()}
    # Join held labels only after the last blind forecast from this series.
    with np.load(path,allow_pickle=False) as z:
        truth,mid = z['target'],z['truth_mid']
    np.testing.assert_array_equal(mid,p.x[meta['row'],meta['window']+1])
    np.testing.assert_array_equal(truth,p.x[meta['row'],meta['window']+2])
    meta.update(truth_mid=mid,mid=pred['memory'][:,0],base_mid=pred['release'][:,0])
    extras = {k:np.concatenate(v) for k,v in states.items()}
    extras.update({k:np.stack(v) for k,v in calibration.items()})
    for tick,label,target in ((1,'paired',truth),(0,'midpoint',mid)):
        outputs = {'y_'+k:v[:,tick] for k,v in pred.items()}
        stem = path.stem.removesuffix('-paired')+'-'+label
        np.savez(out/(stem+'.npz'),**meta,target=target,**outputs,**(extras if tick else {}))
    return dict(tasks=len(configs),queries=cursor,physical_unavailable=skipped,
                physical_rows=int(np.isfinite(pred['physical'][:,0,0]).sum()))


def run(tag):
    torch.set_num_threads(1)
    base,weights,out = Path('arrays')/tag,Path('release_fits')/tag,Path('studies')/('rc'+tag)
    verify(base)
    weights.mkdir(parents=True,exist_ok=False)
    out.mkdir(parents=True,exist_ok=False)
    role = 'val' if tag=='dev' else tag
    inventory,models,hashes = {},{},{}
    lines = Path('evidence/inputs.sha256').read_text().splitlines()
    expected = {name:digest for digest,name in (s.split('  ',1) for s in lines if s)}
    for cls in (CompactPopulationPredictor,PhysicalTimeTransition):
        hashes[cls.__name__] = sha(Path(getfile(cls)))
    previous = None
    for path in sorted(base.glob('*-paired.npz')):
        name,series,_ = path.stem.split('-')
        exclude = family(name)
        if exclude not in models:
            ledger = json.loads(Path(f'evidence/families_{exclude}.json').read_text())
            for seed in SEEDS:
                file = Path(f'families/{exclude}_curriculum_{seed}.pt')
                hashes[str(file)] = sha(file)
                assert hashes[str(file)]==ledger[file.name]['weights']
            models[exclude] = read(exclude,'curriculum')
        if previous!=name:
            panels,previous = load(name),name
            hashes[str(INPUTS[name])] = sha(INPUTS[name])
            assert hashes[str(INPUTS[name])]==expected[str(INPUTS[name])]
        info = evaluate_file(path,panels[int(series)],role,models[exclude],weights,out)
        inventory[path.stem] = dict(**info,excluded_family=exclude)
        print(path.stem,info['tasks'],info['queries'],flush=True)
    assert inventory
    write(weights/'manifest.json',dict(tag=tag,rank=8,steps=100,seed=19,seeds=SEEDS,
          source=sha(Path(__file__)),parent=sha(base/'sealed.sha256'),inputs=hashes,checked=inventory,
          clock='Physical requires identical measured triples in all support and query rows. '
                'Unavailable predictions are NaN. G uses the support mean interval.',
          states='trajectory [query,step,v/h,seed,coordinate], edge_parameters [task,seed,step,r/alpha/penalty]'))
    for folder in (weights,out):
        (folder/'sealed.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(folder.iterdir())))
        verify(folder)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tag',choices=('dev','test','transfer'))
    run(**vars(parser.parse_args()))
