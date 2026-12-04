import json
import sys

import pytest

from src.drug.decision_evaluation import evaluate_decisions


def two_cultures():
    a = dict(unit='left', case='one', protocol='shared', input_id='parent',
             actions=['a', 'b', 'c'], observed=[0, 2, 3], repeats=[[0, 2, 3], [1, 2, 3]],
             predictions={'own': [0, 2, 3], 'right_direction_only': [0, 4, 2],
                          'off_menu_pair': [1, 2, 0], 'multiple': [[0, 2, 3], [3, 2, 0]]})
    b = dict(unit='right', case='two', protocol='shared', input_id='other',
             actions=['c', 'b', 'a'], observed=[3, 0, 2], repeats=[[3, 0, 2], [2, 0, 4]],
             predictions={'own': [3, 0, 2], 'right_direction_only': [1, 2, 0],
                          'off_menu_pair': [0, 1, 2], 'multiple': [3, 0, 2]})
    return dict(direction='minimize', unit_label='culture', outcome_unit='growth',
                train=[dict(unit='train', case='m', actions=['a', 'b', 'c'], observed=[1, 2, 3])],
                test=[a, b], reversal_pairs=[[['left', 'one'], ['right', 'two']]],
                severe_regret_threshold=1)


def test_difference_direction_strict_reversal_and_full_menu():
    panel = two_cultures()
    report = evaluate_decisions(panel)
    r = report['reversal_pairs']
    assert (r['specified_pairs'], r['repeat_supported_pairs'], r['units']) == (1, 1, 2)
    values = r['methods']
    assert values['own'] == dict(pairs=1, contrast_direction_correct=1, strict_reversals=1, both_menu_winners=1)
    assert values['right_direction_only']['contrast_direction_correct'] == 1
    assert values['right_direction_only']['strict_reversals'] == 0
    assert values['off_menu_pair']['strict_reversals'] == 1
    assert values['off_menu_pair']['both_menu_winners'] == 0
    assert values['train_common']['contrast_direction_correct'] == 0
    assert values['multiple']['pairs'] == r['all_methods_matched']['own']['pairs'] == 0
    for row in panel['test']:
        del row['predictions']['multiple']
    assert evaluate_decisions(panel)['reversal_pairs']['all_methods_matched']['own'] == values['own']
    assert report['decision_risk']['methods']['own']['mean_regret'] == report['methods']['own']['scores']['menu_regret']
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('change', ['repeat_tie', 'missing_value', 'disagree', 'one_repeat'])
def test_requires_unique_repeated_winner_for_both_populations(change):
    panel = two_cultures()
    first = panel['test'][0]
    if change == 'one_repeat':
        first['repeats'].pop()
    else:
        first['repeats'][0] = {'repeat_tie': [0, 0, 2], 'missing_value': [0, None, 2],
                                'disagree': [2, 0, 3]}[change]
    r = evaluate_decisions(panel)['reversal_pairs']
    assert r['repeat_supported_pairs'] == 0 and r['excluded'] == {'unconfirmed_winner': 1}


def test_reversal_pairs_require_distinct_sources_and_the_same_protocol_and_menu():
    panel = two_cultures()
    panel['reversal_pairs'] *= 2
    with pytest.raises(ValueError, match='unique'):
        evaluate_decisions(panel)
    panel = two_cultures()
    panel['test'][1]['protocol'] = 'other first segment'
    with pytest.raises(ValueError, match='same first protocol'):
        evaluate_decisions(panel)
    panel = two_cultures()
    panel['test'][1]['actions'][0] = 'new drug or dose'
    with pytest.raises(ValueError, match='same first protocol'):
        evaluate_decisions(panel)


def test_optional_diagnostics_through_cli(tmp_path, monkeypatch):
    from main import main

    source, target = tmp_path / 'menu.json', tmp_path / 'scores.json'
    source.write_text(json.dumps(two_cultures()), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['lcwm', 'evaluate-decisions', '--data', str(source), '--out', str(target)])
    main()
    output = json.loads(target.read_text(encoding='utf-8'))
    assert output['reversal_pairs']['methods']['own']['both_menu_winners'] == 1
    assert output['decision_risk']['methods']['own']['worst_20pct_mean_regret'] == 0
