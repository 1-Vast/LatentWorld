import numpy as np
import pytest

from src.tasks.drug_screening import decision_risk


def test_tail_uses_fractional_mass_equal_units_and_within_draw_ties():
    def case(unit, truth, scores):
        return dict(unit=unit, truth=np.array(truth), pred={
            'method': np.array(scores), 'optimal': np.array([truth])})

    rows = [
        case('A', [10., 0.], [[0., 1e-10], [1., 0.]]),
        case('A', [4., 0.], [[0., 1.]]),
        case('B', [5., -95.], [[1., 0.]]),
    ]
    result = decision_risk(rows, ['method', 'optimal'], 4., 1e-9)
    assert result['cases'] == 3 and result['units'] == 2
    assert result['methods']['method'] == pytest.approx(dict(
        mean_regret=1.625, worst_20pct_mean_regret=5.875, severe_rate=.0625, max_regret=10.))
    assert all(value == 0. for value in result['methods']['optimal'].values())


def test_empty_coverage_keeps_method_names():
    result = decision_risk([], ['own', 'direct'], 0., 1e-9)
    assert result == dict(cases=0, units=0, severe_threshold=0., methods={'own': None, 'direct': None})


@pytest.mark.parametrize('threshold', [True, np.bool_(False), float('nan'), float('inf'), -1., '1', None])
def test_threshold_rejects_invalid_values_even_with_no_matched_rows(threshold):
    with pytest.raises(ValueError, match='threshold'):
        decision_risk([], ['own'], threshold, 1e-9)
