"""Independently re-score sealed EKAR endpoints, decisions and layout bounds."""
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


E = Path('evidence')
ROOT = Path('studies/position')
INPUT = Path('studies/position_input/score.npz')
TAGS = ('main','one_a','one_b','boundary')
SEEDS = ('ensemble','61','419','2053','4099','8209')
ARMS = ('stay','15','17','18')
MENUS = {'all':(0,1,2,3),'switch':(1,2,3)}
CONTRASTS = (('primary',((2,0),(2,1),(2,3))),
             ('all',tuple(combinations(range(4),2))),
             ('switch',tuple(combinations(range(1,4),2))))
TOL = 1.e-8


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_hash(path,expected):
    sha = hashlib.sha256()
    with path.open('rb') as file:
        for part in iter(lambda:file.read(1024**2),b''):
            sha.update(part)
    if sha.hexdigest()!=expected:
        raise ValueError(f'hash mismatch for {path}')
    return expected


def read_arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def load_verified():
    paths = {}
    expected = read_json(E/'position_inputs.json')['roles'][INPUT.name]
    paths[str(INPUT)] = check_hash(INPUT,expected)
    for tag in TAGS:
        for stage in ('blind','observed'):
            root = ROOT/tag
            name = stage+'.npz'
            expected = read_json(root/(stage+'_seal.json'))[name]
            path = root/name
            paths[str(path)] = check_hash(path,expected)
    return paths


def menus(data,y):
    out = {}
    for k in sorted(set(zip(data['day'],data['dose']))):
        i = np.flatnonzero((data['day']==k[0])&(data['dose']==k[1]))
        a = data['arm'][i]
        assert len(i)==7 and len(set(data['well'][i]))==7
        by_arm = [np.flatnonzero(a==j) for j in range(4)]
        assert [len(v) for v in by_arm]==([4,1,1,1] if k[0]<3 else [3,2,1,1])
        levels = y[i,-1]
        change = levels-y[i,4]
        out[k] = dict(index=i,well=data['well'][i],arm=a,by_arm=by_arm,
                      baseline=y[i,4]-y[i,0],cut=y[i,3:5],levels=levels,change=change,
                      level_mean=np.array([levels[j].mean() for j in by_arm]),
                      change_mean=np.array([change[j].mean() for j in by_arm]))
    assert len(out)==9
    return out


def training_reference(panels,day,tag):
    calibration = sorted({d for d,_ in panels if d!=day})
    if tag in ('one_a','one_b'):
        calibration = [calibration[int(tag=='one_b')]]
    samples,values = [],defaultdict(list)
    for (d,dose),p in panels.items():
        if d not in calibration:
            continue
        hold,early,_,late = p['change_mean']
        values[dose].append([hold,early,(early+2*late)/3,late])
        samples.extend(abs(p['change'][i]-p['change'][j]) for i,j in combinations(p['by_arm'][0],2))
    means = {c:np.mean(v,axis=0) for c,v in values.items()}
    return means,np.mean(list(means.values()),axis=0),float(np.median(samples))


def winners(values,allowed):
    best = min(values[i] for i in allowed)
    return tuple(i for i in allowed if values[i]-best<=TOL)


def show(indices):
    return '|'.join(ARMS[i] for i in sorted(set(indices)))


def decision(truth,prediction,options,reference,weak):
    predicted = winners(prediction,options)
    actual = winners(truth,options)
    comp = [truth[i]-truth[j] for i,j in combinations(options,2)]
    estimate = [prediction[i]-prediction[j] for i,j in combinations(options,2)]
    hit = [(.5 if abs(p)<=TOL else float(p*t>0)) for p,t in zip(estimate,comp)]
    valid = [x for x,t in zip(hit,comp) if abs(t)>TOL]
    strong = [x for x,t in zip(hit,comp) if abs(t)>max(TOL,weak)]
    return dict(regret=float(np.mean([truth[i]-min(truth[list(options)]) for i in predicted])),
                hit=len(set(predicted)&set(actual))/len(predicted),
                changed=int(predicted!=winners(reference,options)),
                direction=float(np.mean(valid)) if valid else None,
                strong_direction=float(np.mean(strong)) if strong else None,
                true_ties=sum(abs(t)<=TOL for t in comp),
                predicted_ties=sum(abs(p)<=TOL for p in estimate),
                weak=sum(abs(t)<=max(TOL,weak) for t in comp)),predicted


def calculate(p,forecast,reference,weak,restart):
    # Each recipient has one or six predictions. Keep this axis until squaring
    # factual errors, while computing counterfactual arm means on the full mixture.
    source = forecast[:,None] if forecast.ndim==3 else forecast
    assert source.shape[0]==7 and source.shape[1] in (1,6) and source.shape[2:]==(4,10)
    np.testing.assert_allclose(source[:,:,1:,:2],np.repeat(source[:,:,:1,:2],3,axis=2),atol=2.e-10,rtol=0.)
    shot = source[:,:,:,-1]
    paths = shot-source[:,:,:,1]
    blended = paths.mean((0,1))
    np.testing.assert_allclose(blended-blended[2],shot.mean((0,1))-shot.mean((0,1))[2],
                               atol=2.e-10,rtol=0.)
    out = {}
    for name,t,scope in (('change',p['change'],paths),('level',p['levels'],shot)):
        factual = [scope[i,:,a] for i,a in enumerate(p['arm'])]
        factual_mean = np.array([v.mean() for v in factual])
        mse = np.array([np.mean((factual[i]-target)**2) for i,target in enumerate(t)])
        arm_loss = [float(mse[ids].mean()) for ids in p['by_arm']]
        out.update({f'rmse_factual_{name}_{a}':x for a,x in zip(ARMS,arm_loss)})
        out['rmse_factual_'+name] = np.mean(arm_loss)
        for suffix,estimate in (('mixed',scope.mean((0,1))),
                                ('factual',np.array([factual_mean[j].mean() for j in p['by_arm']]))):
            residual = estimate-p[name+'_mean']
            for group,pairs in CONTRASTS:
                out[f'rmse_{suffix}_{name}_{group}'] = np.mean([(residual[i]-residual[j])**2 for i,j in pairs])
    for i in range(2):
        raw = (source[:,:,0,i].mean(1)-p['cut'][:,i])**2
        out[f'rmse_b{21+i}'] = None if restart else np.mean([raw[j].mean() for j in p['by_arm']])
    choices = {}
    for group,options in MENUS.items():
        metrics,choices[group] = decision(p['change_mean'],blended,options,reference,weak)
        out.update({group+'_'+k:v for k,v in metrics.items()})
    return out,choices,blended


def reduce(items):
    """Compute RMSE across days, retaining squared loss until the final root."""
    result = {}
    for name in items[0][1]:
        daily = defaultdict(list)
        for day,record in items:
            if record[name] is not None:
                daily[day].append(record[name])
        if not daily:
            result[name] = None
        # The constant-policy table stores unprefixed changed and weak as menu means.
        elif name.endswith(('_ties','_weak','_changed')):
            result[name] = sum(sum(v) for v in daily.values())
        else:
            values = [np.mean(v) for v in daily.values()]
            result[name] = np.sqrt(np.mean(values)) if name.startswith('rmse_') else np.mean(values)
    return result


class Audit:
    def __init__(self):
        self.maximum = defaultdict(float)
        self.count = Counter()
        self.roundoff = []

    def expect(self,metric,a,b,where):
        if a is None or b is None:
            assert a is None and b is None,(where,metric,a,b)
        elif isinstance(a,str):
            assert a==b,(where,metric,a,b)
        else:
            err = float(abs(a-float(b)))
            assert err<=2.e-10,(where,metric,a,b)
            self.maximum[where] = max(self.maximum[where],err)
        self.count[where] += 1

    def compare(self,file,records,keys):
        path = E/file
        if not path.is_file():
            path = Path('studies/position_metrics')/file
        with path.open(newline='',encoding='utf-8') as stream:
            stored = list(csv.DictReader(stream))
        assert len(stored)==len(records),(file,len(stored),len(records))
        seen = set()
        for row in stored:
            key = tuple(row[name] for name in keys)
            assert key not in seen,key
            seen.add(key)
            for metric,value in records[key].items():
                self.expect(metric,value,row[metric] or None,file)


def verify_result(tag,panels,both,audit):
    with np.load(ROOT/tag/'blind.npz',allow_pickle=False) as blind:
        assert not set(blind.files)&set(both)
        both = {**{k:blind[k] for k in blind.files},**both}
    assert len(both)==27
    data,summary,days,choices,blend,constants = {},{},{},{},{},defaultdict(list)
    for (day,dose),panel in panels.items():
        by_dose,prior,weak = training_reference(panels,day,tag)
        reference = by_dose[dose]
        checkfile = E/f'position_{tag}_checks.json'
        audit.expect('weak',weak,read_json(checkfile)['weak_threshold_by_day'][str(day)],checkfile.name)
        for group,options in MENUS.items():
            y = panel['change_mean']
            for j in (None,*options):
                if j is None:
                    name,x = 'best_constant',prior
                else:
                    name,x = 'always_'+ARMS[j],np.asarray([float(k!=j) for k in range(4)])
                record,choice = decision(y,x,options,reference,weak)
                for key in ((group,name,''),(group,name,str(day))):
                    constants[key].append((day,record))
                choices[day,dose,group,name,'ensemble'] = choice
            choices[day,dose,group,'reference','ensemble'] = winners(reference,options)
        for name,raw in both.items():
            array = raw[:,panel['index']]
            expected = (5,7,6,4,10) if name in ('swap_h','swap_vis','swap_all') else (5,7,4,10)
            assert array.shape==expected and np.isfinite(array).all(),(tag,name)
            for seed,output in zip(SEEDS,(np.mean(array,axis=0),*array)):
                record,chosen,pred = calculate(panel,output,reference,weak,name.startswith(('R_','restart_')))
                data.setdefault((name,seed),[]).append((day,record))
                if seed=='ensemble':
                    days.setdefault((name,seed,str(day)),[]).append((day,record))
                    blend[day,dose,name] = pred
                for group,choice in chosen.items():
                    choices[day,dose,group,name,seed] = choice
    summary = {key:reduce(value) for key,value in data.items()}
    daily = {key:reduce(value) for key,value in days.items()}
    prefix = f'position_{tag}_'
    audit.compare(prefix+'summary.csv',{k:v for k,v in summary.items() if k[1]=='ensemble'},('method','seed'))
    audit.compare(prefix+'seeds.csv',{k:v for k,v in summary.items() if k[1]!='ensemble'},('method','seed'))
    audit.compare(prefix+'days.csv',daily,('method','seed','day'))
    audit.compare(prefix+'constant.csv',{k:reduce(v) for k,v in constants.items()},('menu','method','day'))
    with (E/(prefix+'seeds.csv')).open(newline='',encoding='utf-8') as f:
        source = {(row['method'],row['seed']):row for row in csv.DictReader(f)}
    paired = {}
    for name in both.keys()-{'T'}:
        t,b = [summary[k,'ensemble'] for k in ('T',name)]
        for metric in ('rmse_mixed_change_primary','rmse_mixed_level_primary','rmse_factual_change_primary',
                       'rmse_factual_change','rmse_factual_level','rmse_b21','rmse_b22',
                       'all_regret','switch_regret'):
            if t[metric] is None or b[metric] is None:
                continue
            loss,ref = t[metric],b[metric]
            pair = dict(T=loss,comparator=ref,absolute_gain=ref-loss,relative_gain=1-loss/ref if ref>=TOL else None)
            for d in (1,2,3):
                pair['day'+str(d)] = daily[name,'ensemble',str(d)][metric]-daily['T','ensemble',str(d)][metric]
            # Verify the exact raw count from already checked component scores.
            # A change of reduction order can move an algebraic tie by a few ulps.
            diff = np.array([summary[name,s][metric]-summary['T',s][metric] for s in SEEDS[1:]])
            raw = np.array([float(source[name,s][metric])-float(source['T',s][metric]) for s in SEEDS[1:]])
            flip = (diff>0)!=(raw>0)
            assert np.all(np.abs(diff[flip])<1.e-12) and np.all(np.abs(raw[flip])<1.e-12)
            if flip.any():
                audit.roundoff.append(dict(tag=tag,method=name,metric=metric,n=int(flip.sum()),
                                           max_abs=float(np.max(np.abs([diff[flip],raw[flip]])))))
            pair['seed_wins'] = int(sum(raw>0))
            paired[name,metric] = pair
    audit.compare(prefix+'paired.csv',paired,('method','metric'))
    return choices,blend


def layout_check(panels,blend,audit):
    """At ratio one the squared-error gap is affine in the shared offsets."""
    days = (1,2,3)
    doses = sorted({c for _,c in panels})
    comparisons = ((2,0),(2,1),(2,3))
    methods = ('T','D','Sum','O')
    baseline,slopes,rmse,scale,rank = {},{},defaultdict(list),{},{}
    for dose in doses:
        subset = [panels[d,dose] for d in days]
        physical_wells = sorted(set(np.concatenate([p['well'] for p in subset])))
        assert len(physical_wells)==8
        scale[dose] = max(np.ptp(p['baseline']) for p in subset)
        for day,panel in zip(days,subset):
            y = panel['change_mean']
            for label,options in MENUS.items():
                gaps = sorted(y[i]-min(y[list(options)]) for i in options)
                for multiplier in (0.,.25,.5,1.,2.):
                    radius = multiplier*scale[dose]
                    eligible = tuple(i for i in options if y[i]-min(y[list(options)])<=2*radius+TOL)
                    rank[str(day),str(dose),label,str(multiplier)] = dict(
                        radius=radius,first_tie_radius=max(0.,gaps[1]-TOL)/2,
                        possible_best=show(eligible),unique=int(len(eligible)==1))
            # Signed multiplicities of the physical position in each outcome contrast.
            incidence = np.zeros((3,len(physical_wells)))
            for k,(i,j) in enumerate(comparisons):
                for arm,sign in ((i,1),(j,-1)):
                    rows = panel['by_arm'][arm]
                    for pos in panel['well'][rows]:
                        incidence[k,physical_wells.index(pos)] = sign/len(rows)
            errors = {}
            for method in methods:
                z = blend[day,dose,method]-y
                errors[method] = np.array([z[i]-z[j] for i,j in comparisons])
                rmse[method].extend(errors[method]**2)
            for method in methods[1:]:
                e,t = errors[method],errors['T']
                baseline[method,dose,day] = np.mean(e**2-t**2)
                slopes[method,dose,day] = 2/3*(e-t)@incidence
    bounds = {}
    for method in methods[1:]:
        origin = np.array([[baseline[method,dose,day] for day in days] for dose in doses])
        linear = {dose:np.stack([slopes[method,dose,day] for day in days]) for dose in doses}
        for multiplier in (0.,.25,.5,1.,2.):
            fixed_penalty = np.mean([scale[c]*np.abs(linear[c].mean(0)).sum() for c in doses])
            varying_penalty = np.stack([scale[c]*np.abs(linear[c]).sum(1) for c in doses])
            daily = (origin-multiplier*varying_penalty).mean(0)
            bounds[method,'1.0',str(multiplier)] = dict(
                rmse_T=np.sqrt(np.mean(rmse['T'])),rmse_base=np.sqrt(np.mean(rmse[method])),
                min_margin_fixed=origin.mean()-multiplier*fixed_penalty,min_margin_day_varying=daily.mean(),
                **{'min_day'+str(day):v for day,v in zip(days,daily)})
    bound_file = 'position_layout_bounds.csv'
    with (E/bound_file).open(newline='',encoding='utf-8') as stream:
        checked = set()
        for row in csv.DictReader(stream):
            if float(row['ratio'])!=1.:
                continue
            key = row['comparator'],'1.0',str(float(row['multiplier']))
            assert key not in checked,key
            checked.add(key)
            for metric,value in bounds[key].items():
                audit.expect(metric,value,row[metric],bound_file)
    assert checked==set(bounds)
    audit.compare('position_layout_ranking.csv',rank,('day','dose','menu','multiplier'))
    return {method:{multiplier:{key:float(value) for key,value in row.items()}
                    for (name,_,multiplier),row in bounds.items() if name==method}
            for method in methods[1:]}


def choice_results(all_choices,panels,gates):
    selections = []
    counts = {}
    for menu,options in MENUS.items():
        actual = {key:winners(panel['change_mean'],options) for key,panel in panels.items()}
        counts[menu] = dict(
            choice_sets=dict(Counter(show(v) for v in actual.values())),
            tied=sum(len(v)>1 for v in actual.values()),
            fixed_optimum=show(set.intersection(*(set(v) for v in actual.values()))))
        for (day,dose),truth in actual.items():
            names = sorted({k[3] for k in all_choices['main'] if k[:3]==(day,dose,menu)})
            for method in names:
                records = {tag:all_choices[tag][day,dose,menu,method,'ensemble'] for tag in TAGS}
                seeds = {tag:[all_choices[tag].get((day,dose,menu,method,s)) for s in SEEDS[1:]]
                         for tag in TAGS}
                populated = [r for values in seeds.values() for r in values if r is not None]
                row = dict(day=day,dose=dose,menu=menu,method=method,actual=show(truth),
                           **{tag:show(value) for tag,value in records.items()})
                row.update({'seed_'+s:show(v) if v is not None else ''
                            for s,v in zip(SEEDS[1:],seeds['main'])})
                row.update({tag+'_seed_union':show(set().union(*(v for v in values if v is not None)))
                            for tag,values in seeds.items()})
                row['possible_best'] = show(set().union(*records.values(),*populated))
                row['stable'] = int(len(set([*records.values(),*populated]))==1)
                row['status'] = 'T_passed_accuracy_screen' if method=='T' and gates else 'exploratory'
                selections.append(row)
    return selections,counts


def run():
    hashes = load_verified()
    score = read_arrays(INPUT)
    assert all(score[k].shape==(63,) for k in ('day','dose','well','arm'))
    assert len(set(zip(score['day'],score['well'])))==63
    audit = Audit()
    all_choices = {}
    for tag in TAGS:
        y = score['boundary' if tag=='boundary' else 'values']
        assert y.shape==(63,13) and np.isfinite(y).all()
        panels = menus(score,y)
        observed = read_arrays(ROOT/tag/'observed.npz')
        all_choices[tag],blend = verify_result(tag,panels,observed,audit)
        if tag=='main':
            layout = layout_check(panels,blend,audit)
            main_panels = panels
    gate = read_json(E/'position_main_checks.json')['screen']['mechanism_screen']
    selection,counts = choice_results(all_choices,main_panels,gate)
    path = E/'position_choices.csv'
    with path.open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=list(selection[0]))
        writer.writeheader()
        writer.writerows(selection)
    report = dict(verified_records=dict(audit.count),max_absolute_error=dict(audit.maximum),
                  strict_win_roundoff=audit.roundoff,
                  sources=hashes,chosen_sets=len(selection),observed_optima=counts,
                  closed_layout_margin_at_unit_ratio=layout,days=3,menus=9,wells=63,
                  methods=27,stable_choice_rows=sum(r['stable'] for r in selection),
                  stable_T_menus={m:sum(r['stable'] for r in selection
                                        if (r['method'],r['menu'])==('T',m)) for m in MENUS},
                  main_accuracy_gate=gate)
    (E/'position_recheck.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    run()
