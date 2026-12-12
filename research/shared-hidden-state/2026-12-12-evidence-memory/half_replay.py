"""Blinded replay of fixed half returns on existing sealed RNA registrations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from evaluate_g import seal
from fit_spectral import normalize
from half_math import channel_terms, close, replay
from moment_eval import data as load_panel
from panels import digest
from score import aggregate, center, put, verify
from sources import sha, write
from trust import Candidates


STUDIES = Path('studies')
OUTPUT = STUDIES / 'half'
EVIDENCE = Path('evidence')
ROLES = ('new','clock','dev','test','transfer')
META = ('row','task','group','unit')


def folder(role, axis):
    return STUDIES / (role+axis if role in ('new','clock') else 'g'+axis+role)


def fallback(p, supports, joined):
    """Match the support eligibility branch in trust.calibrate without fitting risk."""
    eligible = []
    for rows in supports:
        groups = p.block[rows]
        ids = sorted(set(groups),key=lambda k:digest('trust/'+k))
        eligible.append(all((~np.isin(groups,ids[j::4])).sum()>=2
                            for j in range(min(4,len(ids)))))
    if joined:
        assert all(flag==eligible[0] for flag in eligible)
    return [not flag for flag in eligible]


def case(src,cfgs,panel,archived,projected,destination,fresh):
    with np.load(src,allow_pickle=False) as original:
        meta = {k:original[k] for k in META}
        if projected:
            readers, means = original['reader'], original['held_mean']
    use = dict()
    diagnostics = defaultdict(float)
    stored = defaultdict(list)
    for j,cfg in enumerate(cfgs):
        take = meta['task']==j
        te = meta['row'][take]
        cols = cfg['cols']
        supports = [np.asarray(s) for s in cfg['supports']]
        joined = np.array_equal(supports[0],supports[1])
        assert not set(panel.block[te])&set(panel.block[np.concatenate(supports)])
        if not joined:
            assert not set(panel.block[supports[0]])&set(panel.block[supports[1]])
        mu,_ = normalize(panel,cols,supports)
        q = panel.x[te,cols[0]]-mu[0]
        pairs = []
        for k,rows in enumerate(supports):
            x,y = panel.x[rows,cols[k]],panel.x[rows,cols[k+1]]
            pairs.append((x-x.mean(0),y-y.mean(0)))
        banks = [Candidates(*pairs[0],None),
                 Candidates(*pairs[1],pairs[0][0] if joined else None)]
        flags = fallback(panel,supports,joined)
        use[j] = dict(joined=joined,fallback=flags,rows=len(te))
        out,mid,var,check = replay(q,pairs,banks,joined,active=not flags[1])
        k_terms = None
        if any('K' in archive for archive in archived.values()):
            k_terms,check['K_per_seed'] = channel_terms(panel,cfg,q,out['memory'],fresh)
        for key,value in check.items():
            diagnostics[key] = max(diagnostics[key],value)
        for axis,archive in archived.items():
            reader = readers[j] if axis=='h' else None
            means_out = means[j] if axis=='h' else mu
            lifted = {k:(v@reader if reader is not None else v)+means_out[-1] for k,v in out.items()}
            mid_out = (mid@reader if reader is not None else mid)+means_out[1]
            saved = archive['H']
            diagnostics['archived_H_'+axis] = max(diagnostics['archived_H_'+axis],
                                                    close(lifted['H'],saved['y_memory'][take]))
            diagnostics['archived_mid_'+axis] = max(diagnostics['archived_mid_'+axis],
                                                      close(mid_out,saved['mid'][take]))
            if joined:
                for method,key in [('H_local','y_memoryless'),('D1','y_direct')]:
                    check_key = 'archived_'+method+'_'+axis
                    diagnostics[check_key] = max(diagnostics[check_key],close(lifted[method],saved[key][take]))
                check_key = 'archived_half_'+axis
                diagnostics[check_key] = max(diagnostics[check_key],
                                             close(lifted['memory'],archive['I']['y_half'][take]))
            if 'K' in archive:
                k,reliance,pooled,prefix = k_terms if reader is None else k_terms@reader
                k = k+means_out[-1]
                key = 'archived_K_'+axis
                diagnostics[key] = max(diagnostics[key],close(k,archive['K']['y_memory'][take]))
                key = 'K_decoded_'+axis
                diagnostics[key] = max(diagnostics[key],close(k-lifted['memory'],reliance+pooled+prefix))
                lifted.update(d_K_reliance=reliance,d_K_pooled=pooled,d_K_prefix=prefix)
            lifted.update(mid=mid_out,base_mid=saved['base_mid'][take])
            stored[axis].append(lifted)
        stored['variance'].append(var)
    for axis,archive in archived.items():
        store = stored[axis]
        methods = set.intersection(*(set(item) for item in store))
        assert all(set(item)==methods for item in store)
        result = {k:np.concatenate([item[k] for item in store]) for k in sorted(methods)}
        for name in ('K','J'):
            if name in archive:
                result[name] = archive[name]['y_memory']
        if axis!='h':
            result['model_variance'] = np.concatenate(stored['variance'])
        result = {k if k.startswith('d_') or k in ('mid','base_mid','model_variance') else 'y_'+k:v
                  for k,v in result.items()}
        np.savez_compressed(destination[axis]/src.name,**meta,**result)
    return dict(tasks=use,errors=dict(diagnostics))


def read_prior(role,axis,path,expected,optional):
    fields = dict(H=('y_memory','mid','base_mid','y_memoryless','y_direct'),I=('y_half',))
    if optional:
        for k in ('J','K'):
            fields[k] = ('y_memory',)
    result = {}
    for label,keys in fields.items():
        root = STUDIES/({'H':'u','I':'i','J':'j','K':'k'}[label]+axis+role)
        archive = root/path.name
        if not archive.is_file() and label in ('J','K'):
            continue
        with np.load(archive,allow_pickle=False) as z:
            for key in META:
                np.testing.assert_array_equal(z[key],expected[key])
            result[label] = {k:z[k] for k in keys if k in z.files}
    return result


def scores(role,axis,dest,archived,rows,paired,components):
    verify(dest)
    by_cohort = defaultdict(list)
    factors = defaultdict(list)
    for path in sorted(dest.glob('*.npz')):
        name,_,condition = path.stem.split('-')
        with np.load(path,allow_pickle=False) as pred, np.load(archived/path.name,allow_pickle=False) as labels:
            y = labels['target']
            for k in META:
                np.testing.assert_array_equal(pred[k],labels[k])
            task,unit,group = (pred[k] for k in ('task','unit','group'))
            ref = pred['y_memory']-y
            f00,f01,f10,f11 = (pred['y_kernel_'+label]-y for label in
                ('linear_point','linear_smooth','nonlinear_point','nonlinear_smooth'))
            mean_effect = (f10-f00+f11-f01)/2
            variance_effect = (f01-f00+f11-f10)/2
            interaction = f11-f10-f01+f00
            for component,delta,mse in (
                ('nonlinear_middle',mean_effect,((f00**2-f10**2)+(f01**2-f11**2))/2),
                ('uncertainty_smoothing',variance_effect,((f00**2-f01**2)+(f10**2-f11**2))/2),
                ('interaction',interaction,-f11**2+f10**2+f01**2-f00**2)):
                factors[name,condition,component].append((group,unit,np.stack(((delta**2).mean(1),mse.mean(1)),1)))
            if 'y_K' in pred:
                margin = (pred['y_K']-y)+ref
                for label in ('reliance','pooled','prefix'):
                    delta = pred['d_K_'+label]
                    factors[name,condition,'K_'+label].append((group,unit,np.stack(
                        ((delta**2).mean(1),(margin*delta).mean(1)),1)))
            for k in sorted(key for key in pred if key.startswith('y_')):
                err = pred[k]-y
                both = np.stack((ref,err),axis=1)
                dev = np.stack([center(x,task,group,name in ('Jerber','Cuomo')) for x in both.transpose(1,0,2)],axis=1)
                eu = (both**2).mean(-1)
                dc = (dev**2).mean(-1)
                delta = (both[:,0]-both[:,1])
                # Exact MSE saved by replacing this comparator with half.
                loss = np.column_stack((eu,dc,(delta**2).mean(1),
                   (-2*delta*err-delta**2).mean(1)))
                by_cohort[name,condition,k.removeprefix('y_')].append((group,unit,loss))
    for (study,condition,method), records in sorted(by_cohort.items()):
        group,unit,err = (np.concatenate(v) for v in zip(*records))
        labels,raw = aggregate(group,unit,err[:,[0,1,4,5]])
        select = np.isfinite(err[:,2:4]).all(1)
        _,cent = aggregate(group[select],unit[select],err[select,2:4]) if select.any() else (None,None)
        row = dict(role=role,axis=axis,study=study,condition=condition,method=method,
                   people=len(set(unit)),rows=len(err),rmse=float(np.sqrt(raw[:,1].mean())),
                   centered=float(np.sqrt(cent[:,1].mean())) if cent is not None else None)
        rows.append(row)
        draws = np.random.default_rng(187).integers(len(labels),size=(5000,len(labels)))
        boot = raw[draws].mean(1)
        gain = np.divide(boot[:,0],boot[:,1],out=np.ones(len(boot)),where=boot[:,1]>0)
        lo, hi = np.quantile(100*(1-np.sqrt(gain)),[.025,.975])
        mean = raw.mean(0)
        paired.append(dict(role=role,axis=axis,study=study,condition=condition,comparator=method,
                           groups=len(labels),observations=len(err),wins=int((raw[:,1]>raw[:,0]).sum()),
                           improvement_pct=100*(1-np.sqrt(mean[0]/mean[1])) if mean[1]>0 else None,
                           lower_pct=float(lo),upper_pct=float(hi),delta_energy=float(mean[2]),
                           mse_saved=float(mean[3]),centered_mse_saved=float((cent[:,1]-cent[:,0]).mean())
                           if cent is not None else None))
    for (study,condition,component),records in sorted(factors.items()):
        group,unit,values = (np.concatenate(v) for v in zip(*records))
        labels,stats = aggregate(group,unit,values)
        energy,mse = stats.mean(0)
        components.append(dict(role=role,axis=axis,study=study,condition=condition,component=component,
                               groups=len(labels),rms=float(np.sqrt(energy)),mse_saved=float(mse)))


def run(roles,optional):
    reports,rows,paired,components = {},[],[],[]
    if optional:
        import torch
        torch.set_num_threads(1)
    for role in roles:
        for projected in (False,True):
            axis = 'l' if projected else ''
            base = folder(role,axis)
            if not base.is_dir():
                if not projected:
                    raise FileNotFoundError(base)
                continue
            axes = dict(wide='') if not projected else dict(latent='l',h='h')
            checked = {base}
            for code in axes.values():
                checked |= {STUDIES/f'{label}{code}{role}' for label in ('u','i')}
                if optional:
                    checked |= {p for label in ('j','k')
                                if (p:=STUDIES/f'{label}{code}{role}').is_dir()}
            for d in sorted(checked):
                verify(d)
            destination = {key:OUTPUT/f'{role}-{key}' for key in axes}
            candidates = {}
            for path in sorted(base.glob('*.npz')):
                if not path.with_suffix('.json').is_file():
                    continue
                cfgs = json.loads(path.with_suffix('.json').read_text())
                if cfgs and all(len(c['supports'])==2 and len(c['cols'])==3 for c in cfgs):
                    candidates[path] = cfgs
            if not candidates:
                continue
            for d in destination.values():
                d.mkdir(parents=True,exist_ok=False)
            for path,cfgs in candidates.items():
                name,idx,_ = path.stem.split('-')
                panel = load_panel(name,int(idx),projected,role in ('new','clock'))
                with np.load(path,allow_pickle=False) as z:
                    expected = {k:z[k] for k in META}
                archived = {key:read_prior(role,code,path,expected,optional) for key,code in axes.items()}
                reports[role,axis,path.stem] = case(path,cfgs,panel,archived,projected,destination,role in ('new','clock'))
            for key,code in axes.items():
                seal(destination[key])
                scores(role,key,destination[key],STUDIES/f'u{code}{role}',rows,paired,components)
            write(OUTPUT/f'{role}-{axis or "wide"}-diagnostics.json',dict(
                cases={name:report for (r,a,name),report in reports.items() if (r,a)==(role,axis)},
                input_seals={str(directory):sha(directory/'sealed.sha256') for directory in sorted(checked)}))
    if not reports:
        raise RuntimeError('no sealed two-edge registrations found')
    tag = '_'.join(roles)
    put(EVIDENCE/f'half_{tag}.csv',rows)
    put(EVIDENCE/f'half_{tag}_paired.csv',paired)
    put(EVIDENCE/f'half_{tag}_components.csv',components)
    keys = sorted({k for r in reports.values() for k in r['errors']})
    write(EVIDENCE/f'half_{tag}_checks.json',dict(
        cases=len(reports),fallback_tasks=sum(any(task['fallback']) for r in reports.values() for task in r['tasks'].values()),
        maximum_errors={k:max(r['errors'].get(k,0.) for r in reports.values()) for k in keys},
        code=sha(__file__),math=sha(Path('half_math.py'))))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('roles',nargs='*', metavar='ROLE')
    parser.add_argument('--compare-jk',action='store_true',help='Include sealed J/K and decompose K if available.')
    args = parser.parse_args()
    if any(r not in ROLES for r in args.roles) or len(set(args.roles))!=len(args.roles):
        parser.error('unique roles from '+', '.join(ROLES)+' are required')
    run(args.roles or ('new','clock'),args.compare_jk)
