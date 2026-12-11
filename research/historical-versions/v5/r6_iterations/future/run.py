"""Five sequential designs for latent population forecasting on frozen research data."""
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re

import numpy as np

HERE = Path(__file__).resolve().parent
R5 = HERE.parents[1] / 'causal_queries'
SPEC = importlib.util.spec_from_file_location('r5', R5 / 'run.py')
r5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r5)


def score(arms, target, unit):
    return {name: r5.paired_error(value, target, unit) for name, value in arms.items()}


def historical_forecast(history, source, days):
    """Forecast from data through the penultimate day, with no final target array."""
    reference = history.mean(0)
    latest = reference[-1]
    last_span = days[-1] - days[-2]
    recent = last_span*(latest-reference[-2])/(days[-2]-days[-3])
    global_slope = last_span*(latest-reference[0])/(days[-2]-days[0])
    return reference, {'persistence': source, 'last_change': source + recent,
                       'global_change': source + global_slope, 'half_global_change': source + global_slope/2}


def projection_diagnosis(arms, target, unit):
    shift = arms['global_change'] - arms['persistence']
    change = target - arms['persistence']
    assert np.any(shift)
    return {u: {'oracle_weight': float(np.sum(shift[unit == u]*change[unit == u])/np.sum(shift[unit == u]**2)),
                'forecast_shift_mse': float(np.mean(shift[unit == u]**2)),
                'twice_shift_outcome_alignment': float(2*np.mean(shift[unit == u]*change[unit == u]))}
            for u in np.unique(unit)}


def offset_forecast(history, source, days):
    """Compare identity, supervised offset correction and covariance-shaped shrinkage."""
    reference, arms = historical_forecast(history, source, days)
    offsets = history-reference
    start = np.concatenate((offsets[:, 0], offsets[:, 1]))
    end = np.concatenate((offsets[:, 1], offsets[:, 2]))
    relative = source-reference[-1]
    correction = r5.fit(start, end-start, alpha=1., rank=8)(relative)
    # Transfer a scalar decay rate across elapsed times. A fixed training grid
    # includes the identity and compares the same two historical increments.
    durations = np.repeat(np.diff(days[:3]), len(history))
    grid = np.r_[0., np.geomspace(.001, 4., 160)] / min(durations)
    loss = [np.mean((np.exp(-rate*durations)[:, None]*start-end)**2) for rate in grid]
    rate = float(grid[np.argmin(loss)])
    decay = np.exp(-rate*(days[3]-days[2]))
    arms.update(offset_ridge=source+correction, offset_isotropic=reference[-1]+decay*relative,
                global_plus_offset_ridge=arms['global_change']+correction,
                global_plus_offset_isotropic=arms['global_change']+(decay-1)*relative)
    return arms, {'isotropic_rate_per_day': rate, 'rank': 8, 'alpha': 1.}


def closure(history, source):
    """Use the same 0/1/2 population panel in direct and compositional fits."""
    reference = history.mean(0)
    offsets = history-reference
    src = source-reference[0]
    normalizer = np.sum(offsets[:, 0]**2)
    direct = float(np.sum(offsets[:, 0]*offsets[:, 2])/normalizer)
    grid = np.linspace(0, 1.5, 601)
    # The direct model is free to fit each horizon, using the two short edges
    # for its short coefficient and the long edge for its long coefficient.
    short_numerator = np.sum(offsets[:, :-1]*offsets[:, 1:])
    short = float(short_numerator/np.sum(offsets[:, :-1]**2))
    loss = [np.mean((a*offsets[:, :-1]-offsets[:, 1:])**2)
            + np.mean((a*a*offsets[:, 0]-offsets[:, 2])**2) for a in grid]
    shared = float(grid[np.argmin(loss)])
    arms = {'reference_only': np.broadcast_to(reference[2], source.shape),
            'persist_source_offset': reference[2]+src,
            'direct': reference[2]+direct*src,
            'tied_two_step': reference[2]+shared**2*src}
    return arms, {'direct_short': short, 'direct_long': direct, 'tied_step': shared,
                  'tied_long': shared**2,
                  'test_mean_prediction_disagreement': float(np.sqrt(np.mean(((direct-shared**2)*src)**2)))}


def cuomo_experiment(panel):
    mean, counts, split, unit, experiment = [panel[k] for k in ('mean','cells','split','unit','experiment')]
    known = r5.known_endpoint(mean, split, unit, experiment)
    np.testing.assert_allclose(known['scores']['average_change']['macro'], .2521223188177446)
    complete = (counts[:, :3] >= 10).all(1)
    train = complete & (split == 'train')
    test = complete & (split == 'test')
    source, target, units = mean[test, 2], mean[test, 3], unit[test]
    history = mean[train, :3]
    days = np.arange(4)
    _, reference_arms = historical_forecast(history, source, days)
    offset_arms, parameters = offset_forecast(history, source, days)
    # Verify the two altered Day 3 partitions have zero effect on prediction.
    altered = mean.copy()
    altered[:, 3] = 1.e8
    poisoned, _ = offset_forecast(altered[train, :3], altered[test, 2], days)
    for name in offset_arms:
        np.testing.assert_array_equal(offset_arms[name], poisoned[name])
    closure_arms, closure_parameters = closure(history, mean[test, 0])
    return {
        'r1_known_endpoint': known,
        'n_train_complete': int(train.sum()), 'n_test_complete': int(test.sum()),
        'r2_reference': {'scores': score(reference_arms, target, units),
                         'held_out_projection_diagnosis': projection_diagnosis(reference_arms, target, units)},
        'r3_offset': {'parameters': parameters, 'scores': score(offset_arms, target, units),
                      'future_target_mutation_max_prediction_difference': 0.},
        'r4_closure': {'parameters': closure_parameters,
                       'scores': score(closure_arms, mean[test, 2], units)},
    }


def jerber_experiment(panel, excluded_donors=()):
    mean, counts, unit, days = [panel[k] for k in ('mean','counts','unit','days')]
    donor = np.array([re.fullmatch(r'HPSI\d+i-([a-z]{4})_\d+', s, re.I)[1].lower()
                      for s in panel['donor']])
    qualified = (counts >= 10).all(1) & ~np.isin(donor, excluded_donors)
    results = {}
    assert len(np.unique(unit[qualified])) == 2
    for group in np.unique(unit[qualified]):
        train = qualified & (unit != group)
        test = qualified & (unit == group)
        x, y, trained = mean[test, 1], mean[test, 2], mean[train]
        early_reference = trained[:, :2].mean(0)
        historical_shift = early_reference[1]-early_reference[0]
        a = (days[2]-days[1])/(days[1]-days[0])
        early_offset, recent_offset = (trained[:, :2]-early_reference).transpose(1, 0, 2)
        step_decay = np.clip(np.sum(early_offset*recent_offset)/np.sum(early_offset**2), 0., 1.)
        candidate = early_reference[1]+step_decay**a*(x-early_reference[1])
        arms = {'persistence': x,
                'strict_tail_scaled_historical_change': x+a*historical_shift,
                'strict_tail_half_change': x+a*historical_shift/2,
                'strict_tail_isotropic_offset': candidate,
                'known_endpoint_mean': np.broadcast_to(trained[:, 2].mean(0), x.shape),
                'known_endpoint_average_change': x+(trained[:, 2]-trained[:, 1]).mean(0),
                'known_endpoint_rank8': r5.fit(trained[:, 1], trained[:, 2], 1., 8)(x)}
        changed = trained.copy()
        changed[:, 2] = 1.e8
        np.testing.assert_array_equal(changed[:, :2].mean(0), early_reference)
        results[group] = {'n_train': int(train.sum()), 'n_test': int(test.sum()),
                          'time_step_ratio': float(a), 'isotropic_historical_step_decay': float(step_decay),
                          'scores': score(arms, y, unit[test])}
    return results


def main():
    files = {'Cuomo': R5 / 'cuomo_means.npz', 'Jerber': HERE / 'jerber_means.npz'}
    receipt = {'python': platform.python_version(), 'numpy': np.__version__,
               'run_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}}
    with np.load(files['Cuomo'], allow_pickle=False) as panel:
        receipt.update(cuomo_experiment(panel))
    records = HERE.parents[2] / 'v4/r3_followup/observational/evidence/observed_summary.json'
    cuomo_donors = sorted({record['donor_id'] for record in json.loads(records.read_text())['records']})
    with np.load(files['Jerber'], allow_pickle=False) as panel:
        receipt['r5_external_study'] = jerber_experiment(panel)
        jerber_donors = {re.fullmatch(r'HPSI\d+i-([a-z]{4})_\d+', s, re.I)[1].lower()
                        for s in panel['donor']}
        receipt['r5_donor_overlap'] = {'Cuomo_R5_codes': len(cuomo_donors), 'Jerber_codes': len(jerber_donors),
                                       'shared_codes': len(jerber_donors.intersection(cuomo_donors)),
                                       'metadata_sha256': hashlib.sha256(records.read_bytes()).hexdigest()}
        receipt['r5_exclude_shared_codes'] = jerber_experiment(panel, cuomo_donors)
    (HERE / 'result.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
