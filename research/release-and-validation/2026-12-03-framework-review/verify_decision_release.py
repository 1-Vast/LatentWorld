"""Replay the release CLI on the frozen Busch primary-dose clone split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def verify(project, study):
    # The study loader resolves its original RDS and TPM files from its cwd.
    sys.path[:0] = [str(study), str(study/'deps')]
    from data import busch, split
    cwd = Path.cwd()
    try:
        os.chdir(study)
        d = busch()
    finally:
        os.chdir(cwd)
    train, held = split(d)
    actions = list(map(str, d.acts))
    out = study/'results'
    summary = json.loads((out/'summary.json').read_text())['primary']
    diagnostic = json.loads((out/'diagnostics.json').read_text())['primary']
    panel = dict(direction='maximize', unit_label='clone', outcome_unit='toxicity percentage points',
                 train=[], test=[])
    methods = ['predicted', 'direct', 'measured', 'matched_measured_swap', 'matched_predicted_swap']
    with np.load(out/'predictions.npz', allow_pickle=False) as archive:
        for split_name, indices in [('train',train), ('test',held)]:
            for i in indices:
                clone = str(d.ids[i])
                case = dict(unit=clone, case='primary-dose', actions=actions, observed=d.y[i].tolist())
                if split_name == 'test':
                    prefix = 'primary_mixed_'+clone+'_0_'
                    for name in methods:
                        np.testing.assert_array_equal(d.y[i], archive[prefix+name+'_truth'])
                    case.update(input_id=hashlib.sha256(d.s[i].tobytes()).hexdigest(), protocol=str(d.protocol[i]),
                                predictions={k:archive[prefix+k].tolist() for k in methods}, repeats=d.repy[i].T.tolist())
                panel[split_name].append(case)

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)/'decisions.json'
        target = Path(tmp)/'scores.json'
        source.write_text(json.dumps(panel,allow_nan=False),encoding='utf8')
        subprocess.run([sys.executable,str(project/'main.py'),'evaluate-decisions','--data',str(source),
                        '--out',str(target)],cwd=project,stdout=subprocess.DEVNULL,check=True)
        result = json.loads(target.read_text(encoding='utf8'))
    assert len(held)==5 and len(train)==8 and len(actions)==20
    assert result['all_methods_matched']['units']==len(held)
    reference = summary['metrics']['mixed']
    names = {'menu_regret':'regret','menu_hit':'hit','pair_regret':'pair_regret','contrast_rmse':'branch'}
    errors = []
    for method in [*methods,'train_common']:
        actual = result['methods'][method]['scores']
        expected = reference['common' if method=='train_common' else method]
        errors.extend(abs(actual[k]-expected[v]) for k,v in names.items())
    floor = result['hindsight_floor']
    assert floor['groups_with_multiple_units']==floor['input_menu_groups']==2
    errors.append(abs(floor['menu_regret']-diagnostic['deterministic_regret_floor']))
    agreement = result['repeat_reliability']['scores']['top_agreement']
    errors.append(abs(agreement-summary['replicate_crosschoice']['hit']))
    # Compare the entire fitted reference to the frozen training-only vector.
    order = np.argsort(actions)
    with np.load(out/'frozen_baselines.npz', allow_pickle=False) as z:
        for r in result['records']:
            assert r['actions']==[actions[k] for k in order]
            errors.extend(abs(np.asarray(r['common_prediction'])-z['final'][order]))
    maximum = float(max(errors))
    assert maximum<1e-8,maximum
    return dict(train_units=len(train),held_units=len(held),actions=len(actions),methods=len(methods)+1,
                score_and_reference_checks=len(errors),max_abs_difference=maximum,
                hindsight_floor=floor['menu_regret'],repeat_top_agreement=agreement)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    report=verify(a.project.resolve(),a.study.resolve())
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report))
