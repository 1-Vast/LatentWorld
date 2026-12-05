"""Offline candidate ranking against a predeclared measured-expression goal.

Scores are experimental priorities, not efficacy, toxicity, dose recommendations,
calibrated risk, or trajectories. World models alone generate every endpoint.
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
from src.world.data import Archive, QUERY_SOURCE_IDS
from src.world.training import load_experiment, file_hash
from src.world.objectives import require_endpoint_program_support
from src.world.multimodal import validate_query_schema
from src.runtime import setup
from .model import reference_condition


def load_goal(value,feature_names):
    goal=json.loads(Path(value).read_text()) if isinstance(value,(str,Path)) else dict(value)
    mode=goal.get('mode','signed_effect')
    if mode not in ('signed_effect','target_delta'): raise ValueError('goal.mode: signed_effect or target_delta')
    key='weights' if mode=='signed_effect' else 'desired_delta'
    values=goal.get(key)
    if not isinstance(values,dict) or not values: raise ValueError('nonempty goal.'+key+' required')
    known={str(g):i for i,g in enumerate(feature_names)}
    if set(values)-set(known): raise ValueError('goal genes absent from checkpoint gene universe: '+str(sorted(set(values)-set(known))))
    vector=np.zeros(len(feature_names),np.float32); measured=np.zeros(len(feature_names),bool)
    for gene,value in values.items():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value): raise ValueError('finite numeric goal values required')
        vector[known[gene]]=value; measured[known[gene]]=True
    if mode=='signed_effect' and not np.abs(vector).sum(): raise ValueError('goal weights cannot all be zero')
    return goal,mode,vector,measured


def descriptor_support(a,row,registry):
    """A train-support diagnostic. Never presented as a confidence probability."""
    if not bool(a.data['active'][row]): return {'action':'vehicle','nearest_descriptor_distance':0.,'dose_in_training_range':None,'background_seen':None}
    d=a.data
    f=np.concatenate([d['action_'+k+'_x'][row] for k in sorted(a.action_blocks)])
    mask=np.concatenate([d['action_'+k+'_mask'][row] for k in sorted(a.action_blocks)])
    train=np.asarray(registry.get('features',[]),float); tm=np.asarray(registry.get('masks',[]),bool)
    distance=None; coverage=0.
    if train.ndim==2 and len(train) and train.shape[1]==len(f):
        observed=tm&mask[None]; enough=observed.sum(1)>0
        if enough.any():
            count=tm.sum(0); mean=(train*tm).sum(0)/np.maximum(count,1)
            scale=np.sqrt((((train-mean)*tm)**2).sum(0)/np.maximum(count,1)); scale=np.where(scale<.05,1.,scale)
            delta=np.where(observed,(train-np.where(mask,f,0))/scale,0.)
            dist=np.sqrt((delta**2).sum(1)/np.maximum(observed.sum(1),1)); dist[~enough]=np.inf
            j=int(dist.argmin()); distance=float(dist[j]); coverage=float(observed[j].sum()/max(1,mask.sum()))
    cid=str(d['condition_id'][row]) if 'condition_id' in d else None
    bounds=registry.get('dose_ranges',{}).get(cid)
    in_range=None if bounds is None else bool(bounds[0]<=float(d['intensity'][row])<=bounds[1])
    background=str(d['background_id'][row]) if 'background_id' in d else None
    return {'nearest_descriptor_distance':distance,'shared_descriptor_fraction':coverage,
            'dose_in_training_range':in_range,'background_seen':None if background is None else background in registry.get('backgrounds',[]),
            'support_registry_truncated':bool(registry.get('truncated',False))}


def _hours(data, field, row):
    if field in data and np.isfinite(data[field][row]):
        return float(data[field][row])
    return None


def _rank_groups(a):
    # Every candidate comparison conditions on exactly the same measured source.
    # A common background label alone does not establish that equivalence.
    groups=[]; seen={}
    import hashlib
    for i in range(a.n):
        h=hashlib.sha256()
        for key in ('source_x','source_observed','source_valid','coords','coord_valid','paired_x','paired_mask','context_x','context_mask'):
            if key in a.data:
                value=np.asarray(a.data[key][i])
                if key=='source_x': value=np.where(a.data['source_observed'][i]&a.data['source_valid'][i,:,None],value,0)
                elif key=='coords': value=np.where(a.data.get('coord_valid',a.data['source_valid'])[i,:,None],value,0)
                elif key=='paired_x': value=np.where(a.data['paired_mask'][i]&a.data['source_valid'][i,:,None],value,0)
                elif key=='context_x': value=np.where(a.data['context_mask'][i],value,0)
                h.update(key.encode()+str(value.shape).encode()+str(value.dtype).encode())
                h.update(np.nan_to_num(value,nan=0.).tobytes())
        source_ids=tuple(str(a.data[key][i]) for key in QUERY_SOURCE_IDS if key in a.data)
        signature=(h.digest(),source_ids,_hours(a.data,'source_time_hours',i),_hours(a.data,'elapsed_hours',i))
        if signature not in seen: seen[signature]=f'source-{len(seen)+1}'
        background=str(a.data['background_id'][i]) if 'background_id' in a.data else 'unspecified-background'
        groups.append(background+'::'+seen[signature])
    return groups


@torch.no_grad()
def screen(checkpoints,query,goal,out,device='cpu',seed=7,draws=64,steps=12,repeats=4,beta=1.,batch_size=8):
    if isinstance(checkpoints,(str,Path)): checkpoints=[str(checkpoints)]
    if not checkpoints or len(set(map(str,checkpoints)))!=len(checkpoints): raise ValueError('distinct checkpoints required')
    if draws<2 or repeats<2 or steps<1 or beta<0 or not math.isfinite(beta): raise ValueError('draws>=2, repeats>=2, steps>=1 and finite beta>=0')
    a=Archive(query,'query')
    a.require_single_step_query()
    # Duplicate model bytes are not independent ensemble members.
    hashes=[file_hash(p) for p in checkpoints]
    if len(set(hashes))!=len(hashes): raise ValueError('duplicate checkpoint contents do not form an ensemble')
    dev=setup(seed,device); goal_spec,mode,vector,selected=load_goal(goal,a.features)
    panel=a.data['source_observed'] if a.data['source_observed'].ndim==2 else a.data['source_observed'].any(1)
    if (selected[None]&~panel).any(): raise ValueError('ranking goal includes unmeasured source-panel genes; imputation is not a validated goal')
    values=[]; spread=[]; supports=[]; statuses=[]; schema=None
    for path in checkpoints:
        model,p,stats=load_experiment(path,dev)
        validate_query_schema(a.schema(),p['schema'])
        if schema is not None and p['schema']!=schema: raise ValueError('ensemble schema mismatch')
        schema=p['schema']; statuses.append(p.get('data_status','unreported'))
        scores=np.empty((repeats,a.n),float); cell_sd=np.empty_like(scores)
        for repeat in range(repeats):
            gen=torch.Generator(device=dev).manual_seed(seed+repeat*1009)
            common=torch.randn((1,draws,model.world.config.latent),generator=gen,device=dev)
            for start in range(0,a.n,batch_size):
                ix=np.arange(start,min(start+batch_size,a.n)); b=a.batch(ix,stats,dev)
                require_endpoint_program_support(model.world,b['source'],b['source'])
                noise=common.expand(len(ix),-1,-1)
                treated=model(b['source'],b['condition'],n=draws,steps=steps,noise=noise)['expression']
                control=model(b['source'],reference_condition(b['condition']),n=draws,steps=steps,noise=noise)['expression']
                # Use the same nonnegative log-expression projection as predict.
                # Otherwise unphysical values below zero could be rewarded.
                delta=stats.inverse(treated).clamp_min(0)-stats.inverse(control).clamp_min(0)
                chosen=torch.as_tensor(selected,device=dev)
                if mode=='signed_effect':
                    weight=delta.new_tensor(vector)
                    individual=(delta*weight).sum(-1)/weight.abs().sum()
                    score=individual.mean(1)
                else:
                    desired=delta.new_tensor(vector)[chosen]
                    score=-(delta.mean(1)[:,chosen]-desired).square().mean(-1).sqrt()
                    individual=-(delta[:,:,chosen]-desired).square().mean(-1).sqrt()
                scores[repeat,ix]=score.cpu().numpy()
                cell_sd[repeat,ix]=individual.std(1,unbiased=False).cpu().numpy()
        values.append(scores); spread.append(cell_sd)
        supports.append([descriptor_support(a,i,p.get('action_support',{})) for i in range(a.n)])
        del model
    scores=np.stack(values); member_means=scores.mean(1); means=member_means.mean(0)
    ensemble_sd=member_means.std(0,ddof=1) if len(checkpoints)>1 else None
    # Members share each repeat's noise, so retain their covariance when
    # estimating numerical error of the final ensemble mean score.
    repeat_means=scores.mean(0)
    mc_se=repeat_means.std(0,ddof=1)/math.sqrt(repeats)
    priority=means if ensemble_sd is None else means-beta*ensemble_sd
    groups=_rank_groups(a); records=[]
    for i in range(a.n):
        records.append({'query_id':str(a.data.get('query_id',np.arange(a.n).astype(str))[i]),
                        'condition_id':str(a.data['condition_id'][i]) if 'condition_id' in a.data else None,
                        'rank_group':groups[i],'dose':float(a.data['intensity'][i]),'dose_unit':a.dose_unit,
                        'source_time_hours':_hours(a.data,'source_time_hours',i),'elapsed_hours':_hours(a.data,'elapsed_hours',i),
                        'score_mean':float(means[i]),'priority_score':float(priority[i]),
                        'ensemble_std':None if ensemble_sd is None else float(ensemble_sd[i]),
                        'mc_standard_error':float(mc_se[i]),'predicted_cell_score_sd':float(np.mean(np.stack(spread)[:,:,i])),
                        'support_by_member':[s[i] for s in supports]})
    for group in set(groups):
        selected_rows=sorted([r for r in records if r['rank_group']==group],key=lambda r:r['priority_score'],reverse=True)
        for rank,r in enumerate(selected_rows,1): r['rank_within_background']=rank
    records.sort(key=lambda r:(r['rank_group'],r['rank_within_background']))
    result={'task':'offline_endpoint_candidate_prioritization','goal':goal_spec,'endpoint_label':a.endpoint_label,
            'source_kind':a.source_kind,'model_status':statuses,'models':len(checkpoints),'draws':draws,'repeats':repeats,
            'score_unit':'log1p-normalized expression contrast','uncertainty_semantics':{
                'ensemble_std':'between-model sensitivity; unavailable with one model; not calibrated epistemic coverage',
                'mc_standard_error':'numerical error of score_mean across independent repeats of the ensemble-averaged score; shared-noise member covariance retained',
                'predicted_cell_score_sd':'contrast score spread under the model common-noise coupling; not identified biological single-cell effect heterogeneity or uncertainty of the population mean',
                'priority_score':'mean minus beta * ensemble SD when available; heuristic, not a confidence bound',
                'ood':'descriptor/dose/background support diagnostics; no validated OOD probability'},
            'common_noise':'variance reduction only, not identified same-cell counterfactuals','records':records}
    path=Path(out); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    return result
