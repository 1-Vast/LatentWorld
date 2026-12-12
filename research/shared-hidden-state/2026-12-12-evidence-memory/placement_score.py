"""Score the sealed placement trial, with wells nested inside menus and days."""
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np


TOL = 1.e-8
ARMS = ('stay','15','17','18')
ALL = tuple(combinations(range(4),2))
SWITCH = tuple(combinations(range(1,4),2))
PRIMARY = ((2,0),(2,1),(2,3))
SEEDS = (61,419,2053,4099,8209)
DOSES = (1.,3.164,10.)
DAYS = (1,2,3)
SWAPPED = ('swap_h','swap_vis','swap_all')
RESTART = ('restart_keep','restart_clear','R_keep','R_clear','R_direct','R_mean','R_last')
BASELINES = ('O','S','D','Sum','F','DD','Cal','ridge','mean','persist','cutfit')
METHODS = ('T','Dminus','clear','typical','half_T_clear','nearest_h',*BASELINES,*SWAPPED,*RESTART)
PRIMARY_METRIC = 'rmse_mixed_change_primary'


def arm_average(values,actual):
    return np.stack([values[actual==arm].mean(0) for arm in range(4)])


def differences(values,pairs):
    i,j = np.asarray(pairs).T
    values = np.asarray(values,dtype=float)
    return values[i]-values[j]


def choice(values,options):
    values = values[list(options)]
    tied = values<=values.min()+TOL
    return tied/tied.sum()


def decisions(y,p,reference,options,weak):
    pairs = tuple(combinations(options,2))
    actual,predicted = differences(y,pairs),differences(p,pairs)
    identifiable = np.abs(actual)>TOL
    strong = np.abs(actual)>max(TOL,weak)
    hit = np.where(np.abs(predicted)<=TOL,.5,np.sign(predicted)==np.sign(actual))
    w = choice(p,options)
    truth = y[list(options)]
    return dict(
        regret=float(w@(truth-truth.min())),
        hit=float(w@(truth<=truth.min()+TOL)),
        changed=int(not np.array_equal(w,choice(reference,options))),
        direction=float(hit[identifiable].mean()) if identifiable.any() else None,
        strong_direction=float(hit[strong].mean()) if strong.any() else None,
        true_ties=int((~identifiable).sum()),
        predicted_ties=int((np.abs(predicted)<=TOL).sum()),
        weak=int((np.abs(actual)<=max(TOL,weak)).sum()),
        choice='|'.join(ARMS[i] for i,weight in zip(options,w) if weight>0),
    )


def menu_metrics(target,actual,pred,reference,weak,middle=True,swapped=None):
    """Use target [well, time] and seed-averaged pred [well, arm, time].

    If supplied, swapped [well, donor, arm, time] has six valid donor
    predictions per recipient. Donor order has already been validated.
    """
    target_change = target[:,-1]-target[:,1]
    changes = pred[:,:,-1]-pred[:,:,1]
    y = arm_average(target_change,actual)
    p = changes.mean(0)
    y_level = arm_average(target[:,-1],actual)
    p_level = pred[:,:,-1].mean(0)
    rows = np.arange(len(actual))
    factual = changes[rows,actual]
    factual_level = pred[rows,actual,-1]
    out = {}
    for i,block in enumerate((21,22)):
        e = pred[rows,actual,i]-target[:,i]
        out[f'mse_b{block}'] = float(arm_average(e**2,actual).mean()) if middle else None
    for label,t,v in (('change',target_change,factual),('level',target[:,-1],factual_level)):
        loss = (v-t)**2
        if swapped is not None:
            q = swapped[rows,:,actual,-1]
            if label=='change':
                q = q-swapped[rows,:,actual,1]
            loss = ((q-t[:,None])**2).mean(1)
        for arm,error in zip(ARMS,arm_average(loss,actual)):
            out[f'mse_factual_{label}_{arm}'] = float(error)
        out[f'mse_factual_{label}'] = float(arm_average(loss,actual).mean())
    targets = (
        ('mixed_change',y,p),('mixed_level',y_level,p_level),
        ('factual_change',y,arm_average(factual,actual)),
        ('factual_level',y_level,arm_average(factual_level,actual)),
    )
    for label,truth,forecast in targets:
        for name,pairs in (('primary',PRIMARY),('all',ALL),('switch',SWITCH)):
            err = differences(forecast-truth,pairs)
            out[f'mse_{label}_{name}'] = float(np.mean(err**2))
    for arm,truth,level,mixed,factual_mean in zip(
            ARMS,y,y_level,p,arm_average(factual,actual)):
        out[f'actual_change_{arm}'] = float(truth)
        out[f'actual_level_{arm}'] = float(level)
        out[f'mixed_change_{arm}'] = float(mixed)
        out[f'factual_change_{arm}'] = float(factual_mean)
    for label,options in (('all',range(4)),('switch',range(1,4))):
        for key,value in decisions(y,p,reference,options,weak).items():
            out[f'{label}_{key}'] = value
    return out


def validate(score,pred):
    rows = 63
    arrays = [np.asarray(score[k]) for k in ('day','dose','well','arm')]
    day,dose,well,arm = arrays
    assert all(a.shape==(rows,) for a in arrays)
    assert len(set(zip(day,well)))==rows
    assert np.array_equal(np.lexsort((well,dose,day)),np.arange(rows))
    assert np.asarray(score['values']).shape==(rows,13)
    assert np.isfinite(score['values']).all()
    assert set(pred)==set(METHODS)
    for name,p in pred.items():
        tail = (6,4,10) if name in SWAPPED else (4,10)
        assert p.shape==(len(SEEDS),rows,*tail),name
        assert p.dtype==np.float64 and np.isfinite(p).all(),name
    menus = {}
    for d in DAYS:
        for c in DOSES:
            take = np.flatnonzero((day==d)&(dose==c))
            assert len(take)==7
            want = [4,1,1,1] if d!=3 else [3,2,1,1]
            np.testing.assert_array_equal(np.bincount(arm[take],minlength=4),want)
            menus[d,c] = take
    t = pred['T']
    for stop,other in ((2,1),(6,2),(8,3)):
        np.testing.assert_allclose(t[:,:,0,:stop],t[:,:,other,:stop],atol=2.e-10,rtol=0.)
    np.testing.assert_allclose(pred['half_T_clear'],.5*(t+pred['clear']),atol=2.e-10,rtol=0.)
    checks = dict(whole_swap_mixture=0.)
    for take in menus.values():
        unchanged = pred['T'][:,take,:,2:].mean(1)
        moved = pred['swap_all'][:,take,:,:,2:].mean((1,2))
        np.testing.assert_allclose(unchanged,moved,atol=2.e-10,rtol=0.)
        checks['whole_swap_mixture'] = max(checks['whole_swap_mixture'],float(np.max(np.abs(unchanged-moved))))
    return menus,checks


def training_summary(score,menus,test,tag):
    train = [d for d in DAYS if d!=test]
    if tag=='one_a':
        train = train[:1]
    elif tag=='one_b':
        train = train[1:]
    actual = score['arm']
    change = score['values'][:,-1]-score['values'][:,4]
    values = []
    controls = []
    for d in train:
        day = []
        for dose in DOSES:
            rows = menus[d,dose]
            group = actual[rows]
            m = {k:change[rows[group==k]].mean() for k in (0,1,3)}
            day.append([m[0],m[1],(m[1]+2*m[3])/3,m[3]])
            controls.extend(abs(change[a]-change[b]) for a,b in combinations(rows[group==0],2))
        values.append(day)
    by_dose = np.asarray(values).mean(0)
    return by_dose,by_dose.mean(0),float(np.median(controls))


def write_table(path,records):
    columns = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def choice_table(menus,summaries,score):
    result = []
    for (day,dose),rows in menus.items():
        reference,prior,weak = summaries[day]
        y = arm_average(score['values'][rows,-1]-score['values'][rows,4],score['arm'][rows])
        for label,options in (('all',tuple(range(4))),('switch',tuple(range(1,4)))):
            for name,forecast in [('best_constant',prior),*[
                    ('always_'+ARMS[a],np.arange(4)!=a) for a in options]]:
                metric = decisions(y,forecast,reference[DOSES.index(dose)],options,weak)
                result.append(dict(day=day,dose=dose,menu=label,method=name,**metric))
    return result


def pair_report(summary,daily,seeds):
    pooled = {v['method']:v for v in summary}
    by_day = {(v['day'],v['method']):v for v in daily}
    by_seed = {(v['seed'],v['method']):v for v in seeds}
    ref = pooled['T']
    result = []
    for name in METHODS:
        if name=='T':
            continue
        comp = pooled[name]
        for metric in (PRIMARY_METRIC,'rmse_mixed_level_primary','rmse_factual_change_primary',
                       'rmse_factual_change','rmse_factual_level','rmse_b21','rmse_b22',
                       'all_regret','switch_regret'):
            t,b = ref[metric],comp[metric]
            if t is None or b is None:
                continue
            per_day = [by_day[d,name][metric]-by_day[d,'T'][metric] for d in DAYS]
            wins = sum(by_seed[s,name][metric]>by_seed[s,'T'][metric] for s in SEEDS)
            result.append(dict(method=name,metric=metric,T=t,comparator=b,
                               absolute_gain=b-t,relative_gain=1-t/b if b>=TOL else None,
                               day1=per_day[0],day2=per_day[1],day3=per_day[2],seed_wins=int(wins)))
    return result


def gates(summary,daily,seeds,constant,constant_daily):
    model = {v['method']:v for v in summary}
    day = {(v['day'],v['method']):v for v in daily}
    seed = {(v['seed'],v['method']):v for v in seeds}

    def beats(test,base,margin=.05):
        return base>=TOL and test<=(1-margin)*base

    def worsens(test,lesion):
        return test>=TOL and lesion>=1.05*test

    t = model['T']
    checks = {
        'primary_all_baselines':all(beats(t[PRIMARY_METRIC],model[b][PRIMARY_METRIC])
                                    for b in BASELINES),
        'primary_each_day':all(day[d,'T'][PRIMARY_METRIC]<min(
            day[d,b][PRIMARY_METRIC] for b in BASELINES) for d in DAYS),
        'lesion_clear':worsens(t[PRIMARY_METRIC],model['clear'][PRIMARY_METRIC]),
        'lesion_swap':worsens(t['rmse_factual_change'],model['swap_h']['rmse_factual_change']),
        'sensitivity_same_direction':all(
            t[k]<=min(model[b][k] for b in BASELINES)
            for k in ('rmse_factual_change_primary','rmse_mixed_level_primary')),
    }
    checks['placement_seed_wins'] = sum(seed[s,'T'][PRIMARY_METRIC]<min(
        seed[s,b][PRIMARY_METRIC] for b in BASELINES) for s in SEEDS)
    checks['primary_four_seeds'] = checks['placement_seed_wins']>=4
    for k in ('rmse_b21','rmse_b22','rmse_factual_change','rmse_factual_level'):
        best = min(model[b][k] for b in BASELINES)
        checks['noninferior_'+k] = t[k]<=1.02*best
    checks['mechanism_screen'] = all(v for k,v in checks.items() if k!='placement_seed_wins')
    for menu in ('all','switch'):
        k = menu+'_regret'
        best = next(r['regret'] for r in constant if (r['menu'],r['method'])==(menu,'best_constant'))
        checks[menu+'_constant_resolvable'] = best>=TOL
        checks[menu+'_regret_gain'] = (
            bool(t[menu+'_changed'] and beats(t[k],best,.10)) if best>=TOL else None)
        checks[menu+'_regret_no_worse_days'] = all(
            day[r['day'],'T'][k]<=r['regret']+TOL for r in constant_daily
            if (r['menu'],r['method'])==(menu,'best_constant'))
        checks[menu+'_other_simple'] = all(
            beats(t[k],model[b][k],.10) and
            all(day[d,'T'][k]<=day[d,b][k]+TOL for d in DAYS) for b in BASELINES)
        checks[menu+'_other_simple_seeds'] = sum(
            seed[s,'T'][k]<min(seed[s,b][k] for b in BASELINES) for s in SEEDS)
    return checks


def placebo(score,menus):
    result = []
    for (day,dose),rows in menus.items():
        y = arm_average(score['values'][rows,:5],score['arm'][rows])
        for i in range(5):
            for left,right in ALL:
                result.append(dict(day=day,dose=dose,block=i+18,first=ARMS[left],second=ARMS[right],
                                   difference=float(y[left,i]-y[right,i])))
    return result


def check():
    """Regression fixture that distinguishes pair-wise loss from average-then-loss."""
    arm = np.array([0,0,0,0,1,2,3])
    y = np.zeros((7,10))
    y[:,-1] = arm
    pred = np.zeros((7,4,10))
    pred[:,:,-1] = np.arange(4)
    ref = np.arange(4)
    p = menu_metrics(y,arm,pred,ref,.1)
    np.testing.assert_allclose(
        [p['mse_factual_change'],p['mse_mixed_change_primary'],p['all_regret'],p['all_hit']],
        [0.,0.,0.,1.],rtol=0.,atol=0.)
    swaps = np.repeat(pred[:,None],6,axis=1)
    swaps[:,:3,:,-1] += 1
    swaps[:,3:,:,-1] -= 1
    q = menu_metrics(y,arm,swaps.mean(1),ref,.1,swapped=swaps)
    np.testing.assert_allclose(
        [q['mse_factual_change'],q['mse_factual_level'],q['mse_mixed_change_primary']],
        [1.,1.,0.],rtol=0.,atol=0.)
    tied = decisions(ref,np.zeros(4),ref,range(4),.1)
    np.testing.assert_allclose([tied['regret'],tied['hit'],tied['direction']],[1.5,.25,.5])
    assert decisions(np.zeros(4),ref,ref,range(4),.1)['direction'] is None
    return dict(swap_pair_mse=q['mse_factual_change'],swap_mixed_mse=q['mse_mixed_change_primary'],
                tied_regret=tied['regret'])


def run(score,pred,tag):
    """Score externally verified prediction packets without fitting or predicting."""
    if tag not in ('main','one_a','one_b','boundary'):
        raise ValueError(f'unknown placement score tag {tag!r}')
    fixture = check()
    menus,validated = validate(score,pred)
    summaries = {d:training_summary(score,menus,d,tag) for d in DAYS}
    rows = []
    for (day,dose),index in menus.items():
        origin_reference,_,weak = summaries[day]
        ref = origin_reference[DOSES.index(dose)]
        y,arm = score['values'][index,3:],score['arm'][index]
        for name in METHODS:
            p = pred[name][:,index]
            for at,seed in enumerate(('ensemble',*SEEDS)):
                draw = p.mean(0) if at==0 else p[at-1]
                swapped = draw if name in SWAPPED else None
                if swapped is not None:
                    draw = swapped.mean(1)
                scores = menu_metrics(y,arm,draw,ref,weak,name not in RESTART,swapped)
                rows.append(dict(day=day,dose=dose,method=name,seed=str(seed),
                                 wells=len(arm),pairs=42 if swapped is not None else 0,**scores))
    ensemble = [r for r in rows if r['seed']=='ensemble']
    summary = reduce_menus(ensemble,('method','seed'))
    daily = reduce_menus(ensemble,('method','seed','day'))
    seed_scores = reduce_menus([r for r in rows if r['seed']!='ensemble'],('method','seed'))
    # Keep numeric seed identity in the decision reduction, and stable seed strings in the CSVs.
    integer_seeds = [dict(r,seed=int(r['seed'])) for r in seed_scores]
    constants = choice_table(menus,summaries,score)
    const_summary = reduce_menus(constants,('menu','method'))
    const_daily = reduce_menus(constants,('menu','method','day'))
    paired = pair_report(summary,daily,integer_seeds)
    screen = gates(summary,daily,integer_seeds,const_summary,const_daily)
    report = dict(tag=tag,days=len(DAYS),menus=len(menus),wells=63,factual_swaps=42,
                  scores=fixture,validation=validated,screen=screen,
                  weak_threshold_by_day={str(d):summaries[d][2] for d in DAYS})
    evidence = Path('evidence')
    private = Path('studies/position_metrics')
    private.mkdir(parents=True,exist_ok=True)
    for suffix,table in (
            ('summary',summary),('days',daily),('seeds',seed_scores),('paired',paired),
            ('constant',const_summary+const_daily),('placebo',placebo(score,menus))):
        output = evidence/f'position_{tag}_{suffix}.csv'
        write_table(output,table)
        if output.stat().st_size>=900_000:
            output.replace(private/output.name)
    write_table(private/f'position_{tag}_menus.csv',rows)
    (evidence/f'position_{tag}_checks.json').write_text(
        json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


def reduce_menus(rows,keys):
    """Equal concentration within day, equal day across the summary."""
    menus = defaultdict(list)
    for row in rows:
        menus[tuple(row[k] for k in keys)].append(row)
    out = []
    for values,group in sorted(menus.items()):
        result = dict(zip(keys,values))
        daily = defaultdict(list)
        for item in group:
            daily[item['day']].append(item)
        result.update(days=len(daily),menus=len(group))
        fields = [k for k in group[0] if k not in keys and k not in ('day','dose')
                  and not isinstance(group[0][k],str)]
        for field in fields:
            if field.endswith(('_ties','_weak','_changed')) or field in ('wells','pairs'):
                result[field] = int(sum(v[field] for v in group))
                continue
            days = []
            for items in daily.values():
                keep = [v[field] for v in items if v[field] is not None]
                if keep:
                    days.append(np.mean(keep))
            mean = float(np.mean(days)) if days else None
            if field.startswith('mse_'):
                metric = 'rmse_'+field.removeprefix('mse_')
                result[metric] = float(np.sqrt(mean)) if days else None
                if 'day' not in keys:
                    result['worst_day_'+metric] = float(np.sqrt(max(days))) if days else None
            else:
                result[field] = mean
        out.append(result)
    return out
