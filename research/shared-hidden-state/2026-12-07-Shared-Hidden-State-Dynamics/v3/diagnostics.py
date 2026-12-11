"""Frozen natural windows, design support, and first-leg estimator diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist


def decompose(design, schedule, fit, weights):
    means = np.vstack([np.average(design[fit & col], axis=0, weights=weights[col[fit]]) for col in schedule.T])
    conditional = design - schedule @ means
    scale = conditional[fit].std(0)
    scale[scale < 1e-8] = 1
    q = conditional / scale
    _, singular, basis = np.linalg.svd(q[fit] * np.sqrt(weights[:, None]), full_matrices=False)
    return q, singular, basis


def run(prior, state, out):
    sys.path[:0] = [str(prior/'code'), str(state/'code')]
    import probe
    from matched_rollout import strict_rows, row_groups, common_by_context
    evidence = prior/'evidence'
    frozen = json.loads((evidence/'frozen_config.json').read_text())
    manifest_path = evidence/'split_manifest.json'
    assert probe.digest(manifest_path) == frozen['split_sha256']
    manifest, pop, _, clouds, _ = probe.load(manifest_path, True)
    indexed = {r['edge_index']:r for r in manifest['edges']}
    previous = {(r['role'],r['trajectory_id'],r['target_id']):r for r in manifest['edges']}
    paths = [evidence/name/'predictions.npz' for name in ('development-final','historical-7')]
    for path in paths:
        assert probe.digest(path) == json.loads(path.with_name('verify.json').read_text())['npz_sha256']
    with np.load(paths[0],allow_pickle=False) as dev, np.load(paths[1],allow_pickle=False) as hist:
        keep = strict_rows(dev,hist)
        rows = [indexed[int(hist['edge'][i])] for i in keep]
        mask = hist['mask'][keep]
        embedding = {str(pid): v[:pop[pid]['cells']].astype(float) for pid,v in zip(hist['R1b_population_ids'],hist['R1b_embeddings'])}
    first = [previous[(r['role'],r['trajectory_id'],r['source_id'])] for r in rows]
    fit = np.array([r['role']=='fit' for r in rows]); groups = row_groups(rows)
    roles = np.array([r['role'] for r in rows]); studies = np.array([r['background_id'] for r in rows])
    components = np.array([r['component'] for r in rows])
    pairs = [(probe.time_key(a),probe.time_key(b)) for a,b in zip(first,rows)]
    keys = sorted({key for key,train in zip(pairs,fit) if train})
    schedule = np.array([[key==s for s in keys] for key in pairs])
    assert schedule.sum(1).min()==1
    start_bags = [embedding[a['source_id']] for a in first]
    x = np.stack([a.mean(0) for a in start_bags]); var = np.stack([a.var(0) for a in start_bags])
    mid = np.stack([embedding[r['source_id']].mean(0) for r in rows])
    y = np.stack([clouds[r['target_id']].mean(0,dtype=float)-clouds[r['source_id']].mean(0,dtype=float) for r in rows])
    weights = probe.weights(groups[fit]); weights *= len(weights)/weights.sum()
    width = len(keys)
    center = common_by_context(schedule,fit,mid,groups,probe.weights)
    y_center = common_by_context(schedule,fit,y,groups,probe.weights)
    base = np.c_[schedule,x]
    fixed = probe.Ridge(np.c_[schedule[fit],mid[fit]],y[fit],groups[fit],100,width)
    reference = fixed(np.c_[schedule,center])
    phase_distance, spectrum, basis = decompose(x,schedule,fit,weights)
    standardized = probe.Ridge(base[fit],mid[fit],groups[fit],100,width).design(base)
    weighted_design = standardized[fit]*np.sqrt(weights[:,None])
    # Generalize the Ridge spectrum to the exact schedule/state penalty ratios.
    nuisance = weighted_design[:,:1]
    nuisance /= np.linalg.norm(nuisance)
    pen_design = weighted_design[:,1:] / np.sqrt(np.r_[np.full(width,.1),np.ones(x.shape[1])])
    pen_design -= nuisance @ (nuisance.T @ pen_design)
    _, penalized_singular, penalized_basis = np.linalg.svd(pen_design,full_matrices=False)
    scale = float(penalized_singular[0]**2)
    lambdas = [('original',100),('near_zero',scale*1e-10)] + [(f'rel_{i}',scale*10.**i) for i in range(-4,3)]
    estimators = {name:probe.Ridge(base[fit],mid[fit],groups[fit],alpha,width)(base) for name,alpha in lambdas}
    sw = np.sqrt(weights[:,None]); state_target=(mid-center)[fit]*sw
    latent_u, latent_s, latent_v = np.linalg.svd(phase_distance[fit]*sw,full_matrices=False)
    for rank in (4,8):
        estimators[f'tsvd{rank}'] = center + phase_distance @ ((latent_v[:rank].T / latent_s[:rank]) @ (latent_u[:,:rank].T @ state_target))
    design = phase_distance[fit]*sw
    projection = design @ np.linalg.lstsq(design,state_target,rcond=1e-8)[0]
    _, _, responses = np.linalg.svd(projection,full_matrices=False)
    coef = np.linalg.lstsq(design,state_target,rcond=1e-8)[0]
    estimators['rrr4'] = center+phase_distance @ coef @ responses[:4].T @ responses[:4]
    # Four-component weighted PLS via successive rank-one deflation.
    xx, yy = design.copy(), state_target.copy()
    axes, loadings, responses = [], [], []
    for _ in range(4):
        u, _, _ = np.linalg.svd(xx.T @ yy,full_matrices=False)
        axis = u[:,0]; score = xx @ axis; norm = score @ score
        xload, yload = xx.T @ score/norm, yy.T @ score/norm
        xx -= np.outer(score,xload); yy -= np.outer(score,yload)
        axes.append(axis); loadings.append(xload); responses.append(yload)
    directions = np.column_stack(axes)
    estimators['pls4'] = center+phase_distance @ directions @ np.linalg.solve(np.asarray(loadings) @ directions,np.asarray(responses))
    d2 = cdist(phase_distance,phase_distance[fit],'sqeuclidean'); train_d2=d2[fit]
    band = np.median(train_d2[train_d2>0]); kernel=np.exp(-d2/(2*band))
    estimators['rbf'] = center+kernel @ (sw*np.linalg.solve(kernel[fit]*sw*sw.T+np.eye(fit.sum()),state_target))
    raw = np.stack([clouds[a['source_id']].mean(0,dtype=float) for a in first]); raw_mean=raw[fit].mean(0)
    _,_,raw_basis=np.linalg.svd(raw[fit]-raw_mean,full_matrices=False)
    for name,feature in [('pcvar',np.c_[x,var]),('rna16',(raw-raw_mean) @ raw_basis[:16].T)]:
        ds=np.c_[schedule,feature]
        estimators[name]=probe.Ridge(ds[fit],mid[fit],groups[fit],100,width)(ds)
    arms = {'common':y_center,'phase':reference,'observed':fixed(np.c_[schedule,mid]),
            'persistence':fixed(base),'direct':probe.Ridge(base[fit],y[fit],groups[fit],100,width)(base)}
    arms.update({name:fixed(np.c_[schedule,z]) for name,z in estimators.items()})
    for reader_alpha in (10,1000):
        read = probe.Ridge(np.c_[schedule[fit],mid[fit]],y[fit],groups[fit],reader_alpha,width)
        arms[f'reader_{reader_alpha}']=read(np.c_[schedule,estimators['original']])
    poisoned = y.copy(); poisoned[~fit] = 1e7
    assert np.array_equal(fixed.coef,probe.Ridge(np.c_[schedule[fit],mid[fit]],poisoned[fit],groups[fit],100,width).coef)
    poisoned_mid=mid.copy(); poisoned_mid[~fit]=-1e7
    original=probe.Ridge(base[fit],poisoned_mid[fit],groups[fit],100,width)(base)
    assert np.array_equal(original,estimators['original'])
    base_mse=probe.mean_losses(reference,y,mask)
    metrics={}
    for name,guess in arms.items():
        err=probe.mean_losses(guess,y,mask); energy=probe.mean_losses(guess-reference,np.zeros_like(y),mask)
        metrics[name]=(err,energy,(base_mse+energy-err)/2)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'per_edge.csv').open('w',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['edge','role','culture','trajectory','component','arm','mse','energy','alignment','phase_mse'])
        for i,r in enumerate(rows):
            for name,values in metrics.items():
                writer.writerow([r['edge_index'],roles[i],*groups[i],components[i],name,*(a[i] for a in values),base_mse[i]])
    results={}
    for split in ('development','historical_dev'):
        results[split]={}
        for label in ['all',*sorted(set(studies)),*sorted(set(groups[roles==split,0]))]:
            use=(roles==split)&((label=='all')|(studies==label)|(groups[:,0]==label))
            results[split][label]={}
            for name,values in metrics.items():
                mse,energy,alignment=(probe.grouped(a[use],groups[use]) for a in values)
                base_error=probe.grouped(base_mse[use],groups[use]); z=estimators.get(name)
                results[split][label][name]=dict(rmse=np.sqrt(mse),energy=energy,alignment=alignment,
                    normalized=alignment/np.sqrt(base_error*energy) if energy>0 else None,
                    oracle_alpha=max(0,alignment/energy) if energy>0 else None,
                    latent_mse=probe.grouped(np.mean((z-mid)**2,axis=1)[use],groups[use]) if z is not None else None)
    def stats(mat, train, weight):
        s=np.linalg.svd(mat[train]*np.sqrt(weight[:,None]),compute_uv=False)
        positive=s[s>s[0]*1e-8]; energy=positive**2; probabilities=energy/energy.sum()
        return dict(singular=s.tolist(),rank=len(positive),effective_rank=np.exp(-np.sum(probabilities*np.log(probabilities))),condition=positive[0]/positive[-1])
    folds=[]
    for component in sorted(set(components[fit])):
        hold=fit&(components==component); available=fit&~hold
        supported=hold & np.any(schedule[:,schedule[available].any(0)],axis=1)
        folds.append(dict(component=component,hold=int(hold.sum()),potential_phase_support=int(supported.sum()),remaining=int(available.sum())))
    support={}
    for split in ('development','historical_dev'):
        for stud in sorted(set(studies)):
            use=(roles==split)&(studies==stud)
            rank=(spectrum > spectrum[0]*.01).sum(); reps=phase_distance[use]
            distance=np.linalg.norm(reps-reps@basis[:rank].T@basis[:rank],axis=1)/np.maximum(np.linalg.norm(reps,axis=1),1e-12)
            leverage=np.sum((reps@basis.T)**2/(spectrum**2+100),axis=1)
            support[f'{split}/{stud}']=dict(rank_at_1pct=int(rank),median_projection_residual=float(np.median(distance)),median_leverage=float(np.median(leverage)),max_leverage=float(leverage.max()))
    coef_masked = fixed.coef[-x.shape[1]:] / fixed.scale[-x.shape[1]:,None]
    sensitivity = penalized_basis[:,-x.shape[1]:] @ (coef_masked*probe.Ridge(base[fit],mid[fit],groups[fit],100,width).scale[-x.shape[1]:,None])
    receipt=dict(split_sha256=frozen['split_sha256'],fit_edges=int(fit.sum()),folds=folds,
        poison_checks={'reader_heldout_second_delta':True,'generator_heldout_midpoint':True},
        input_support=support, raw_design=stats(standardized,fit,weights),residualized=stats(phase_distance,fit,weights),
        unweighted_residualized=stats(phase_distance,fit,np.ones(fit.sum())),
        phase_weights={str(key):float(weights[schedule[fit,i]].sum()) for i,key in enumerate(keys)},
        penalized_singular_values=penalized_singular.tolist(), response_direction_rms=np.sqrt(np.mean(sensitivity**2,axis=1)).tolist(),
        penalties={name:dict(alpha=alpha,factors=(penalized_singular**2/(penalized_singular**2+alpha)).tolist(),
                           df=float(1+np.sum(penalized_singular**2/(penalized_singular**2+alpha)))) for name,alpha in lambdas},score=results)
    (out/'diagnostics.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('prior','state','out'): parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    run(args.prior,args.state,args.out)
