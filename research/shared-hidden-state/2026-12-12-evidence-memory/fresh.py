"""Seal the frozen models before intake. Check completeness before and after scoring."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from compact import projection
from conditional import KINDS
from holdout import CHRONIC, STUDIES, panels
from new_studies import SCHEDULES, tasks, run
from score import put, verify
from sources import sha, write
from src.world.paired import PairedPopulationTransition
from training import SEEDS
from verify_controller import check_panel


LOCK = Path('evidence/new_lock.sha256')


def lock():
    files = []
    for family in ('none','blood'):
        ledger = Path('evidence',f'families_{family}.json')
        record = json.loads(ledger.read_text())
        files.append(ledger)
        for k in KINDS:
            for seed in SEEDS:
                path = Path('families')/f'{family}_{k}_{seed}.pt'
                assert sha(path)==record[path.name]['weights']
                files.append(path)
    for pattern in ('fits/*.pt','orthogonal/*.pt','models/*.pt','src/**/*.py','evidence/holdout-*.md'):
        members = list(Path('.').glob(pattern))
        assert members
        files.extend(members)
    scripts = ('sources panels holdout_registry holdout new_studies study_controls fresh '
               'evaluate_g forecast_g conditional fit_conditional family_tasks verify_controller '
               'compact score controls release_controls evaluate_context evaluate_bound forecast '
               'bounded fit_bounded calibrate reconstruction memory training grid retention '
               'eval_retention spectral fit_spectral eval_spectral')
    files.extend(Path(name+'.py') for name in scripts.split())
    files.extend(map(Path,['PROTOCOL_G.md','COMPACT.md','evidence/targets.md','evidence/spectral.json',
                           'evidence/population_models.json','evidence/inputs.sha256']))
    return ''.join(f'{sha(p)}  {p}\n' for p in sorted(set(files)))


def coverage():
    a,b,_ = projection()
    full = next(panels(STUDIES[0],all_features=True))
    index = {g:j for j,g in enumerate(full.genes)}
    assert np.isfinite(full.x[:,:,[index[k] for k in [*a,*b]]]).all()
    totals = {}
    for name in (*STUDIES,CHRONIC):
        rows = {s:0 for s in SCHEDULES}
        for p in panels(name):
            assert np.isfinite(p.x[p.observed]).all()
            for s in SCHEDULES:
                cfgs,info = tasks(p,s)
                if cfgs:
                    rows[s] += len(info['row'])
        assert rows['paired']>0 and rows['disjoint']==2*rows['paired']
        totals[name] = rows
    write('evidence/new_registered.json',totals)
    return totals


def review():
    expected = json.loads(Path('evidence/new_registered.json').read_text())
    model = PairedPopulationTransition.load('models/population_none.pt')
    records = {}
    for code in ('new','clock','newl','newh','newrc'):
        folder = Path('studies')/code
        verify(folder)
        if code in ('newh','newrc'):
            continue
        for path in sorted(folder.glob('*.npz')):
            name,j,_ = path.stem.split('-')
            small = code=='newl'
            p = list(panels(name,all_features=small))[int(j)]
            records[code+'/'+path.stem] = check_panel(path,p,model,small)
    write('evidence/new_api.json',dict(verified=records,queries=sum(r['queries'] for r in records.values()),
          maximum=max(max(r['errors'].values()) for r in records.values())))
    with open('evidence/new_paired.csv') as fp:
        scores = list(csv.DictReader(fp))
    summary = []
    for cond,model_name,control in sorted({(s['condition'],s['model'],s['control']) for s in scores}):
        cells = [s for s in scores if (s['condition'],s['model'],s['control'])==(cond,model_name,control)]
        if cond=='paired' and control in ('tuned_path','tuned_direct'):
            assert tuple(sorted(s['study'] for s in cells))==tuple(sorted(STUDIES))
            assert all(int(s['rows'])==expected[s['study']][cond] for s in cells)
        x = [float(s['improvement_pct']) for s in cells]
        wins = sum(t>0 for t in x)
        result = ''
        if cond=='paired' and control in ('tuned_path','tuned_direct'):
            result = bool(wins>=2 and np.mean(x)>=1 and min(x)>=-2)
        summary.append(dict(condition=cond,model=model_name,control=control,studies=len(x),study_wins=wins,
                            macro_pct=np.mean(x),worst_pct=min(x),threshold_met=result))
    assert sum(s['threshold_met']!='' for s in summary)==2
    put(Path('evidence/new_summary.csv'),summary)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=['lock','run','review'])
    mode = ap.parse_args().mode
    torch.set_num_threads(1)
    if mode=='lock':
        snapshot = lock()
        with LOCK.open('x') as f:
            f.write(snapshot)
        print(sha(LOCK))
    else:
        assert LOCK.read_text()==lock()
        if mode=='run':
            print(coverage(),flush=True)
            run()
        else:
            review()
