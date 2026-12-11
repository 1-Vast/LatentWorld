"""Matched response-supervision exploration on frozen natural differentiation."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


def encode_arms(x, y, phase, seed, steps):
    rng = np.random.default_rng(seed)
    wrong = np.arange(len(x))
    for p in np.unique(phase):
        ix = rng.permutation(np.flatnonzero(phase == p))
        wrong[ix] = np.roll(ix, 1)
    assert np.any(wrong != np.arange(len(x)))
    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    shift = torch.nn.functional.one_hot(torch.tensor(phase)).float()
    for arm in ('reconstruction','response','shuffled'):
        torch.manual_seed(seed)
        encoder = nn.Sequential(nn.Linear(16,24),nn.Tanh(),nn.Linear(24,8))
        decoder = nn.Linear(8,16)
        reader = nn.Linear(8+shift.shape[1],16)
        optimizer = torch.optim.Adam([*encoder.parameters(),*decoder.parameters(),*reader.parameters()],lr=.01)
        for _ in range(steps):
            z = encoder(x_tensor)
            mse = (decoder(z)-x_tensor).square().mean()
            response_mse = (reader(torch.cat([z,shift],1))-y_tensor[wrong if arm=='shuffled' else np.arange(len(x))]).square().mean()
            loss = mse + (response_mse if arm!='reconstruction' else 0)
            optimizer.zero_grad(); loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in encoder.parameters())
            optimizer.step()
        yield arm,encoder,{'reconstruction_mse':float(mse.detach()),'response_mse':float(response_mse.detach()),
                           'parameters':sum(p.numel() for m in (encoder,decoder,reader) for p in m.parameters()),
                           'active_parameters':sum(p.numel() for m in ((encoder,decoder) if arm=='reconstruction' else (encoder,decoder,reader)) for p in m.parameters()),
                           'changed_labels':int(np.sum(wrong!=np.arange(len(x)))) if arm=='shuffled' else 0}


def run(prior,state,out,budget):
    sys.path[:0] = [str(prior/'code'),str(state/'code')]
    import probe
    from matched_rollout import strict_rows,row_groups,common_by_context
    torch.set_num_threads(budget['cpu_threads'])
    evidence=prior/'evidence'
    manifest_path=evidence/'split_manifest.json'
    frozen=json.loads((evidence/'frozen_config.json').read_text())
    assert probe.digest(manifest_path)==frozen['split_sha256']
    manifest,pop,_,clouds,_=probe.load(manifest_path,True)
    lookup={r['edge_index']:r for r in manifest['edges']}
    previous={(r['role'],r['trajectory_id'],r['target_id']):r for r in manifest['edges']}
    paths=[evidence/n/'predictions.npz' for n in ('development-final','historical-7')]
    for path in paths:
        assert probe.digest(path)==json.loads(path.with_name('verify.json').read_text())['npz_sha256']
    with np.load(paths[0],allow_pickle=False) as dev,np.load(paths[1],allow_pickle=False) as hist:
        take=strict_rows(dev,hist)
        rows=[lookup[int(hist['edge'][i])] for i in take]
        masks=hist['mask'][take]
        swaps=[[lookup[int(hist['edge'][i])]['source_id'] for i in trial] for trial in hist['current_swap'][:,take]]
        pcs={str(pid):z[:pop[pid]['cells']].mean(0,dtype=float) for pid,z in zip(hist['R1b_population_ids'],hist['R1b_embeddings'])}
    first=[previous[(r['role'],r['trajectory_id'],r['source_id'])] for r in rows]
    fit=np.array([r['role']=='fit' for r in rows]); groups=row_groups(rows)
    a=[r['source_id'] for r in first]; b=[r['source_id'] for r in rows]; c=[r['target_id'] for r in rows]
    x0,x1,x2=(np.stack([pcs[i] for i in ids]) for ids in (a,b,c))
    y=np.stack([clouds[i].mean(0,dtype=float) for i in c])
    keys=[(probe.time_key(i),probe.time_key(j)) for i,j in zip(first,rows)]
    vocabulary=sorted({key for key,use in zip(keys,fit) if use})
    schedule=np.array([[key==known for known in vocabulary] for key in keys])
    assert np.all(schedule.sum(1)==1)
    auxiliary=[r for r in manifest['edges'] if r['role']=='fit']
    ax=np.stack([pcs[r['source_id']] for r in auxiliary]); ay=np.stack([pcs[r['target_id']]-pcs[r['source_id']] for r in auxiliary])
    phase_keys=sorted({probe.time_key(r) for r in auxiliary})
    phase=np.array([phase_keys.index(probe.time_key(r)) for r in auxiliary])
    phase_dummy=np.eye(len(phase_keys))[phase]
    phase_delta=common_by_context(phase_dummy,np.ones(len(ax),bool),ay,row_groups(auxiliary),probe.weights)
    ay-=phase_delta
    center=ax.mean(0); scale=ax.std(0); scale[scale<1e-8]=1
    standardized=(ax-center)/scale
    _,_,vecs=np.linalg.svd(standardized,full_matrices=False)
    n_schedule=schedule.shape[1]
    results=[]; fit_records=[]
    for seed in budget['seeds']:
        rng=np.random.default_rng(seed)
        orders=[rng.permutation(np.flatnonzero(fit & col)) for col in schedule.T]
        models=[('pca',None,{})]+list(encode_arms(standardized,ay/scale,phase,seed,budget['representation_updates_per_seed_per_arm']))
        for arm,model,record in models:
            def encode(data):
                data=(data-center)/scale
                if model is None:
                    return data @ vecs[:8].T
                with torch.no_grad():
                    return model(torch.tensor(data,dtype=torch.float32)).numpy().astype(float)
            z0,z1,z2=map(encode,(x0,x1,x2))
            swap_z=encode(np.array([[pcs[i] for i in draw] for draw in swaps]))
            for fraction in budget['temporal_label_fractions']:
                selected=np.sort(np.concatenate([ix[:max(1,int(np.ceil(fraction*len(ix))))] for ix in orders]))
                use=np.isin(np.arange(len(rows)),selected)
                fit_records.append(dict(seed=seed,arm=arm,fraction=fraction,paths=[rows[i]['edge_index'] for i in selected],**record))
                fit_reader=probe.Ridge(np.c_[schedule[use],z1[use]],y[use],groups[use],100,n_schedule)
                first_head=probe.Ridge(np.c_[schedule[use],z0[use]],z1[use],groups[use],100,n_schedule)
                predicted=first_head(np.c_[schedule,z0]); observed=fit_reader(np.c_[schedule,z1])
                direct=probe.Ridge(np.c_[schedule[use],z0[use]],y[use],groups[use],100,n_schedule)
                phase_z=common_by_context(schedule,use,z1,groups,probe.weights)
                preds={'observed':observed,'predicted':fit_reader(np.c_[schedule,predicted]),
                       'common':common_by_context(schedule,use,y,groups,probe.weights),'direct':direct(np.c_[schedule,z0]),
                       'phase_state':fit_reader(np.c_[schedule,phase_z]),
                       'persistence_state':fit_reader(np.c_[schedule,z0])}
                # Both heads see identical midpoint and endpoint labels.
                first_design = np.c_[schedule,np.zeros(len(rows))]
                second_design = np.c_[schedule,np.ones(len(rows))]
                pair_schedule = np.r_[first_design[use],second_design[use]]
                pair_groups = np.r_[groups[use],groups[use]]
                pair_targets = np.r_[z1[use],z2[use]]
                endpoint_reader = probe.Ridge(np.c_[schedule[use],z2[use]],y[use],groups[use],100,n_schedule)
                for name, recursive in (('shared_recursive',True),('shared_direct',False)):
                    pair_state = np.r_[z0[use],(z1 if recursive else z0)[use]]
                    operator = probe.Ridge(np.c_[pair_schedule,pair_state],pair_targets,pair_groups,100,n_schedule+1)
                    midpoint = operator(np.c_[first_design,z0])
                    endpoint = operator(np.c_[second_design,midpoint if recursive else z0])
                    preds[name] = endpoint_reader(np.c_[schedule,endpoint])
                    if recursive:
                        fitted = operator(np.c_[pair_schedule,pair_state])
                        location = fitted.mean(0)
                        _, _, directions = np.linalg.svd(fitted-location,full_matrices=False)
                        subspace = directions[:4]
                        def restrict(values):
                            return location + ((values-location) @ subspace.T) @ subspace
                        reduced = restrict(operator(np.c_[second_design,restrict(midpoint)]))
                        preds['shared_recursive_rank4'] = endpoint_reader(np.c_[schedule,reduced])
                loss={k:probe.mean_losses(v,y,masks) for k,v in preds.items()}
                loss['swapped']=np.mean([probe.mean_losses(fit_reader(np.c_[schedule,v]),y,masks) for v in swap_z],axis=0)
                loss['midpoint_mse']=np.mean((predicted-z1)**2,axis=1)
                for k in ('observed','predicted'):
                    energy=probe.mean_losses(preds[k]-preds['phase_state'],np.zeros_like(y),masks)
                    loss[k+'_energy']=energy
                    loss[k+'_alignment']=(loss['phase_state']+energy-loss[k])/2
                for i in np.flatnonzero(~fit):
                    row=rows[i]
                    results.append(dict(seed=seed,arm=arm,fraction=fraction,fit_windows=len(selected),edge=row['edge_index'],role=row['role'],
                                        study=row['background_id'],culture=groups[i,0],trajectory=groups[i,1],component=row['component'],
                                        **{name:float(values[i]) for name,values in loss.items()}))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'per_edge.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    info=dict(auxiliary_edges=len(auxiliary),auxiliary_unique_trajectories=len({r['trajectory_id'] for r in auxiliary}),
              auxiliary_edges_overlapping_full_window_legs=len({r['edge_index'] for r in auxiliary}&{r['edge_index'] for i in np.flatnonzero(fit) for r in (first[i],rows[i])}),
              split_sha256=frozen['split_sha256'], archive_hashes={p.parent.name:probe.digest(p) for p in paths},
              budget=budget, fits=fit_records,script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'run.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('prior','state','out','budget'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    run(a.prior,a.state,a.out,json.loads(a.budget.read_text()))
