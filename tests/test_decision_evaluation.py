import json
import sys

import pytest

from src.drug.decision_evaluation import evaluate_decisions


def panel():
    return {
        'direction':'minimize', 'unit_label':'plate', 'outcome_unit':'growth',
        'train':[{'unit':'x','case':'m','actions':['a','b'],'observed':[6.,7.]}],
        'test':[
            {'unit':'p','case':'m','input_id':'same','protocol':'t','actions':['a','b'],
             'observed':[8.,5.], 'predictions':{'open':[6.,7.], 'tied':[4.,4.]},
             'repeats':[[8.,5.],[6.,8.]]},
            {'unit':'q','case':'m','input_id':'same','protocol':'t','actions':['b','a'],
             'observed':[6.,3.], 'predictions':{'open':[7.,6.], 'tied':[[4.,4.],[7.,6.]]},
             'repeats':[[7.,4.],[8.,6.]]}
        ]}


def test_canonical_actions_ties_repeats_and_frozen_reference():
    p = panel()
    r = evaluate_decisions(p)
    assert r['methods']['open']['scores'] == pytest.approx(
        dict(menu_regret=1.5, menu_hit=.5, pair_regret=1.5, contrast_rmse=3.))
    assert r['methods']['tied']['scores']['menu_hit'] == .625
    assert r['hindsight_floor'] == dict(menu_regret=1.5, input_menu_groups=1, groups_with_multiple_units=1)
    assert r['repeat_reliability']['scores']['top_agreement'] == .5
    assert r['all_methods_matched']['cases'] == 2
    assert [c['common_prediction'] for c in r['records']] == [[6.,7.],[6.,7.]]
    p['test'][1]['observed'] = [1000.,-2000.]
    assert [c['common_prediction'] for c in evaluate_decisions(p)['records']] == [[6.,7.],[6.,7.]]
    p['test'][1]['protocol'] = 'other time'
    assert evaluate_decisions(p)['hindsight_floor']['menu_regret'] == 0


def test_train_and_test_weights_and_floor_same_as_unit_macro_objective():
    p=panel()
    p['direction']='maximize'
    p['train'] += [dict(p['train'][0],case='repeat'),dict(p['train'][0],unit='y',observed=[0.,1.])]
    p['test'][0]['observed']=[6.,0.]
    p['test'][1]['observed']=[4.,0.]  # b is first here
    p['test'].append(dict(p['test'][0],case='extra',protocol='other',observed=[5.,6.]))
    r=evaluate_decisions(p)
    assert r['hindsight_floor']['menu_regret']==1.5
    assert r['records'][0]['common_prediction']==[3.,4.]
    assert r['methods']['train_common']['scores']['menu_regret']==1.5
    assert r['hindsight_floor']['input_menu_groups']==2


def test_partial_coverage_keeps_full_menus_and_reports_matched_metrics():
    p=panel()
    p['test'][0]['predictions']['tied']=[4.,None]
    p['test'][1]['common_context']='unseen'
    p['test'].append(dict(p['test'][1],case='partial',observed=[None,4.],repeats=None))
    r=evaluate_decisions(p)
    assert r['measured_complete_cases']==2
    assert r['methods']['open']['cases']==2 and r['methods']['tied']['cases']==1
    assert r['methods']['train_common']['cases']==1
    assert r['methods']['open']['matched_to_train_common']['method']['menu_regret']==3.
    assert r['methods']['tied']['matched_to_train_common']['train_common'] is None
    assert r['all_methods_matched']['units']==0
    assert r['records'][1]['common_prediction']==[None,None]
    assert not r['records'][2]['scores']
    json.dumps(r,allow_nan=False)


def test_regret_improvements_costs_and_cross_repeat_cost_use_unit_weights():
    p = panel()
    # The common policy chooses a. Choosing b gains 3 on p and loses 3 on q.
    p['test'][0]['predictions']['switch'] = [7., 6.]
    p['test'][1]['predictions']['switch'] = [6., 7.]  # actions in reverse order
    p['test'].append(dict(p['test'][1], case='another menu',
                          predictions={'switch': [6., 7.]}))
    report = evaluate_decisions(p)
    matched = report['methods']['switch']['matched_to_train_common']
    assert matched['regret_changes'] == {'regret_reduced': 1.5, 'regret_added': 1.5}
    assert matched['method']['menu_regret'] == matched['train_common']['menu_regret']
    # Cross-repeat shortfalls for p are 2 and 3, for q both are 0.
    assert report['repeat_reliability']['scores']['cross_repeat_menu_regret'] == 1.25
    p['test'][0]['repeats'] = [[0., 0.], [0., 4.]]
    # On p, a tied choice incurs 2 in the second repeat and 0 in reverse.
    assert evaluate_decisions(p)['repeat_reliability']['scores']['cross_repeat_menu_regret'] == .5


@pytest.mark.parametrize('kind', ['duplicate','overlap','direction','actions','bad_vector','bad_number','method'])
def test_rejects_ambiguous_or_invalid_manifests(kind):
    p=panel()
    if kind=='duplicate':p['test'].append(p['test'][0])
    if kind=='overlap':p['test'][0]['unit']='x'
    if kind=='direction':p['direction']='up'
    if kind=='actions':p['test'][0]['actions']=['a','a']
    if kind=='bad_vector':p['test'][0]['observed']=[1]
    if kind=='bad_number':p['test'][0]['predictions']['open']=[float('nan'),0]
    if kind=='method':p['test'][0]['predictions']['train_common']=[0,0]
    with pytest.raises(ValueError):evaluate_decisions(p)


def test_public_cli(tmp_path,monkeypatch):
    from main import main
    inp, out = tmp_path/'decisions.json', tmp_path/'scores.json'
    inp.write_text(json.dumps(panel()),encoding='utf8')
    monkeypatch.setattr(sys,'argv',['lcwm','evaluate-decisions','--data',str(inp),'--out',str(out)])
    main()
    assert json.loads(out.read_text(encoding='utf8'))['hindsight_floor']['menu_regret']==1.5
