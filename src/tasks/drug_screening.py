"""Offline candidate ranking against a predeclared measured-expression goal.

Scores are experimental priorities, not efficacy, toxicity, dose recommendations,
calibrated risk, or trajectories. World models alone generate every endpoint.
"""
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, isfinite
from numbers import Real
from pathlib import Path
import json
import math
import numpy as np
import torch
from src.world.data import Archive, QUERY_SOURCE_IDS
from src.world.training import load_experiment, file_hash
from src.world.objectives import require_endpoint_program_support
from src.world.encoder import validate_query_schema
from src.runtime import setup
from src.world.action import reference_condition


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


TIE_ATOL = 1e-9


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def _array(values, count, name, *, multiple=False):
    # JSON null denotes a missing observation or prediction. Refuse other
    # nonnumeric values (including booleans) and nonfinite numeric inputs.
    raw = np.asarray(values, dtype=object)
    if multiple and raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != (2 if multiple else 1) or raw.shape[-1] != count or not raw.size:
        raise ValueError(f'{name} must have one value per action')
    for x in raw.flat:
        if x is not None and (isinstance(x, (bool, np.bool_)) or
                              not isinstance(x, (int, float, np.number)) or not np.isfinite(x)):
            raise ValueError(f'{name} must contain finite numbers or null')
    return raw.astype(float)


def _cases(records, sign, *, test):
    result = []
    seen = set()
    for row in records:
        unit = _label(row['unit'], 'unit')
        case = _label(row['case'], 'case')
        if (unit, case) in seen:
            raise ValueError(f'duplicate decision case {unit}/{case}')
        seen.add((unit, case))
        actions = row['actions']
        if not isinstance(actions, (list, tuple)) or len(actions) < (2 if test else 1):
            raise ValueError('require a candidate menu with at least two test actions or one train action')
        action_ids = [_label(x, 'action') for x in actions]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError('duplicate action in menu')
        order = np.argsort(action_ids)
        count = len(order)
        rec = dict(unit=unit, case=case, actions=tuple(action_ids[i] for i in order),
                   context=_label(row.get('common_context', 'all'), 'common_context'),
                   truth=sign * _array(row['observed'], count, 'observed')[order])
        if test:
            predicted = {}
            for name, values in row.get('predictions', {}).items():
                _label(name, 'method')
                if name == 'train_common':
                    raise ValueError('train_common is reserved for the training-only reference')
                predicted[name] = (None if values is None else
                                   sign * _array(values, count, name, multiple=True)[:, order])
            reps = row.get('repeats')
            rec.update(input_id=_label(row['input_id'], 'input_id'), protocol=_label(row['protocol'], 'protocol'),
                       pred=predicted, repeats=None if reps is None else
                       sign * _array(reps, count, 'repeats', multiple=True)[:, order])
        result.append(rec)
    return result


def _common(train):
    observations = defaultdict(lambda: defaultdict(list))
    for row in train:
        for action, value in zip(row['actions'], row['truth']):
            if np.isfinite(value):
                observations[row['context'], action][row['unit']].append(value)
    return {key: float(np.mean([np.mean(v) for v in units.values()]))
            for key, units in observations.items()}


def _score(truth, predictions):
    a, b = np.triu_indices(len(truth), 1)
    actual = truth[a] - truth[b]
    diff = predictions[:, a] - predictions[:, b]
    tops = abs(predictions - predictions.max(axis=1, keepdims=True)) <= TIE_ATOL
    weights = tops / tops.sum(axis=1, keepdims=True)
    pair_loss = np.where(abs(diff) <= TIE_ATOL, abs(actual) / 2,
                         np.where(actual * diff < 0, abs(actual), 0))
    return dict(menu_regret=float(np.mean(weights @ (truth.max() - truth))),
                menu_hit=float(np.mean(weights @ (abs(truth - truth.max()) <= TIE_ATOL))),
                pair_regret=float(pair_loss.mean()),
                contrast_rmse=float(np.sqrt(np.mean((diff - actual) ** 2, axis=1)).mean()))


def _macro(observations):
    units = defaultdict(list)
    for unit, scores in observations:
        units[unit].append(scores)
    if not units:
        return None
    first = next(iter(units.values()))[0]
    return {k: float(np.mean([np.mean([v[k] for v in vv]) for vv in units.values()]))
            for k in first}


def _floor(rows):
    if not rows:
        return dict(menu_regret=None, input_menu_groups=0, groups_with_multiple_units=0)
    counts = Counter(r['unit'] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r['input_id'], r['protocol'], r['context'], r['actions']].append(r)
    total = 0.
    shared = 0
    for members in groups.values():
        # Menu choices must be identical for equal available input. Weight each
        # independent unit equally even when it spans several cases or groups.
        losses = [(r['truth'].max() - r['truth']) / counts[r['unit']] for r in members]
        total += np.sum(losses, axis=0).min()
        shared += len({r['unit'] for r in members}) > 1
    return dict(menu_regret=float(total / len(counts)), input_menu_groups=len(groups),
                groups_with_multiple_units=shared)


def _regret_changes(rows, method):
    """Split case-level regret changes before averaging within independent units."""
    changes = []
    for row in rows:
        baseline = row['scores']['train_common']['menu_regret']
        gain = baseline - row['scores'][method]['menu_regret']
        changes.append((row['unit'], dict(regret_reduced=max(gain, 0.),
                                          regret_added=max(-gain, 0.))))
    return _macro(changes)


def evaluate_decisions(panel):
    """Score precomputed functional predictions; see docs/DECISION_EVALUATION.md."""
    direction = panel['direction']
    if direction not in ('maximize', 'minimize'):
        raise ValueError('direction must be maximize or minimize')
    unit_label = _label(panel['unit_label'], 'unit_label')
    outcome_unit = _label(panel['outcome_unit'], 'outcome_unit')
    sign = 1 if direction == 'maximize' else -1
    train = _cases(panel['train'], sign, test=False)
    test = _cases(panel['test'], sign, test=True)
    if not test:
        raise ValueError('test must contain held-out decision cases')
    if {r['unit'] for r in train} & {r['unit'] for r in test}:
        raise ValueError('independent units must be disjoint across train and test')
    common = _common(train)
    metrics = {}
    repeats = []
    details = []
    complete = []
    names = sorted({'train_common'} | {m for r in test for m in r['pred']})
    for r in test:
        truth = r['truth']
        base = np.array([common.get((r['context'], a), np.nan) for a in r['actions']])[None]
        r['pred']['train_common'] = base
        valid = bool(np.isfinite(truth).all())
        if valid:
            complete.append(r)
        scores = {}
        for name, p in r['pred'].items():
            if valid and p is not None and np.isfinite(p).all():
                scores[name] = _score(truth, p)
        r['scores'] = scores
        usable = [] if r['repeats'] is None else [rep for rep in r['repeats'] if np.isfinite(rep).all()]
        agreement = None
        if len(usable) >= 2:
            tops = [abs(rep - rep.max()) <= TIE_ATOL for rep in usable]
            agreement = float(np.mean([np.count_nonzero(u & v) / (u.sum() * v.sum())
                                       for u, v in combinations(tops, 2)]))
            # Select on one replicate and measure its shortfall on a distinct replicate.
            # Both orders count, so storage order has no effect.
            cross_regret = np.mean([(rep.max() - rep[picked]).mean()
                                    for i, picked in enumerate(tops)
                                    for j, rep in enumerate(usable) if i != j])
            repeats.append((r['unit'], dict(top_agreement=agreement,
                                            cross_repeat_menu_regret=float(cross_regret))))
        details.append(dict(unit=r['unit'], case=r['case'], actions=r['actions'], measured_complete=valid,
                            common_prediction=[float(sign*v) if np.isfinite(v) else None for v in base[0]],
                            scores=scores, complete_repeats=len(usable), repeat_top_agreement=agreement))
    def summarize(subset, method):
        return _macro((r['unit'], r['scores'][method]) for r in subset)

    for name in names:
        eligible = [r for r in complete if name in r['scores']]
        matched = [r for r in eligible if 'train_common' in r['scores']]
        metrics[name] = dict(cases=len(eligible), units=len({r['unit'] for r in eligible}),
                             scores=summarize(eligible, name), hindsight_floor=_floor(eligible),
                             matched_to_train_common=dict(cases=len(matched), units=len({r['unit'] for r in matched}),
                                 method=summarize(matched, name), train_common=summarize(matched, 'train_common'),
                                 regret_changes=_regret_changes(matched, name)))
    shared = [r for r in complete if all(name in r['scores'] for name in names)]
    result = dict(unit_label=unit_label, outcome_unit=outcome_unit, direction=direction, test_cases=len(test),
                test_units=len({r['unit'] for r in test}), measured_complete_cases=len(complete),
                hindsight_floor=_floor(complete), methods=metrics, records=details,
                all_methods_matched=dict(cases=len(shared), units=len({r['unit'] for r in shared}),
                    scores={name:summarize(shared, name) for name in names}, hindsight_floor=_floor(shared)),
                repeat_reliability=dict(cases=len(repeats), units=len({unit for unit,_ in repeats}),
                                        scores=_macro(repeats)))
    if 'reversal_pairs' in panel:
        result['reversal_pairs'] = decision_reversals(test, panel['reversal_pairs'], names, TIE_ATOL)
    if 'severe_regret_threshold' in panel:
        result['decision_risk'] = decision_risk(shared, names, panel['severe_regret_threshold'], TIE_ATOL)
    return result


def _winner(scores, atol):
    if not np.isfinite(scores).all():
        return None
    winners = np.flatnonzero(scores.max() - scores <= atol)
    return int(winners[0]) if len(winners) == 1 else None


def _confirmed_winner(row, atol):
    winner = _winner(row['truth'], atol)
    repeats = row['repeats']
    if winner is not None and repeats is not None and len(repeats) >= 2:
        if all(_winner(rep, atol) == winner for rep in repeats):
            return winner
    return None


def _case_key(ref):
    if not isinstance(ref, (list, tuple)) or len(ref) != 2 or not all(isinstance(x, str) for x in ref):
        raise ValueError('each reversal case reference must be [unit, case]')
    return tuple(ref)


def decision_reversals(rows, pairs, names, atol):
    """Pairs must come from the same fold. Compare one decision policy per side."""
    if not isinstance(pairs, list):
        raise ValueError('reversal_pairs must be a list of case pairs')
    indexed = {(r['unit'], r['case']): r for r in rows}
    confirmed = {key: _confirmed_winner(row, atol) for key, row in indexed.items()}
    seen, units, details = set(), set(), []
    skipped = Counter()
    totals = {n: dict(pairs=0, contrast_direction_correct=0, strict_reversals=0,
                      both_menu_winners=0) for n in names}
    matched = {n: counts.copy() for n, counts in totals.items()}
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('each reversal pair must have two case references')
        left_key, right_key = map(_case_key, pair)
        identity = frozenset((left_key, right_key))
        if identity in seen or left_key[0] == right_key[0]:
            raise ValueError('reversal pairs must be unique and compare distinct units')
        seen.add(identity)
        if left_key not in indexed or right_key not in indexed:
            raise ValueError('reversal pair refers to an unknown test case')
        left, right = indexed[left_key], indexed[right_key]
        if any(left[k] != right[k] for k in ('protocol', 'context', 'actions')):
            raise ValueError('reversal pairs require the same first protocol, context and action menu')
        a, b = confirmed[left_key], confirmed[right_key]
        if a is None or b is None:
            skipped['unconfirmed_winner'] += 1
            continue
        if a == b:
            skipped['same_winner'] += 1
            continue
        units.update((left_key[0], right_key[0]))
        scored = {}
        for name in names:
            x, y = left['pred'].get(name), right['pred'].get(name)
            # Multiple replacements in two cases need an explicit joint pairing.
            if x is None or y is None or len(x) != 1 or len(y) != 1:
                continue
            x, y = x[0], y[0]
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                continue
            lx, ry = float(x[a] - x[b]), float(y[a] - y[b])
            scored[name] = dict(pairs=1, contrast_direction_correct=int(lx - ry > atol),
                                strict_reversals=int(lx > atol and ry < -atol),
                                both_menu_winners=int(_winner(x, atol) == a and _winner(y, atol) == b))
        for name, measures in scored.items():
            for k, v in measures.items():
                totals[name][k] += v
                if len(scored) == len(names):
                    matched[name][k] += v
        details.append(dict(left=left_key, right=right_key, winners=[left['actions'][a], left['actions'][b]],
                            scores=scored))
    return dict(specified_pairs=len(pairs), repeat_supported_pairs=len(details), units=len(units),
                excluded=dict(skipped), methods=totals, all_methods_matched=matched, records=details)


def decision_risk(rows, names, threshold, tie_atol):
    """Score matched cases in utility space, with equal weight per independent unit."""
    if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
            or not isfinite(threshold) or threshold < 0):
        raise ValueError('severe regret threshold must be a finite nonnegative number')
    counts = Counter(row['unit'] for row in rows)
    result = dict(cases=len(rows), units=len(counts), severe_threshold=float(threshold), methods={})
    for name in names:
        if not rows:
            result['methods'][name] = None
            continue
        # Each action has one observed regret per case even across multiple draws.
        mass = defaultdict(float)
        for row in rows:
            scores = row['pred'][name]
            top = abs(scores - scores.max(axis=1, keepdims=True)) <= tie_atol
            probability = (top / top.sum(axis=1, keepdims=True)).mean(axis=0)
            case_weight = 1. / (len(counts) * counts[row['unit']])
            regret = row['truth'].max() - row['truth']
            for index in np.flatnonzero(probability):
                mass[float(regret[index])] += case_weight * float(probability[index])

        # Split the boundary atom when its weight straddles the worst 20%.
        remaining, tail_sum = .2, 0.
        for loss in sorted(mass, reverse=True):
            included = min(remaining, mass[loss])
            tail_sum += included * loss
            remaining -= included
            if remaining <= 0.:
                break
        result['methods'][name] = dict(
            worst_20pct_mean_regret=tail_sum / .2,
            severe_rate=fsum(weight for loss, weight in mass.items() if loss > threshold),
            max_regret=max(mass),
            mean_regret=fsum(loss * weight for loss, weight in mass.items()))
    return result
