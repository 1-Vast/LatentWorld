"""Score prespecified origin-order reversals on exact-day recipient measurements."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from pdtx_support import ACTIONS, HISTORIES, coverage, load_source, post_treated


def measure(values, log_scale):
    scaled = np.asarray(values, dtype=float) / 200.
    observations = np.log(scaled) if log_scale else scaled
    n = len(observations)
    total = observations.sum()
    leave_one = (total - observations) / (n - 1)
    return (float(total / n), float(leave_one.min()), float(leave_one.max()))


def contrast(first, second):
    low = first[1] - second[2]
    high = first[2] - second[1]
    return {'mean_difference': first[0] - second[0], 'delete_one_range': [low, high]}


def score(arms, histories, suffixes, log_scale):
    h, k = histories
    effect = [contrast(measure(arms[h, a], log_scale), measure(arms[k, a], log_scale))
              for a in suffixes]
    d, v = [item['mean_difference'] for item in effect]
    l, r = [item['delete_one_range'] for item in effect]
    return {'history_contrasts': effect, 'double_difference': d - v,
            'reversal': d * v < 0,
            'reversal_after_any_one_mouse_per_arm': (l[0] > 0 and r[1] < 0) or (l[1] < 0 and r[0] > 0)}


def enrollment_order(frame):
    baseline = frame.loc[frame['Day'].eq(0)]
    by_mouse = baseline.groupby(['Previous_Treatment', 'Cohort', 'Mouse'])['Volume']
    comparisons = {}
    for method in ('mean', 'min', 'max'):
        sizes = by_mouse.agg(method).reset_index()
        arms = {(h, a): rows['Volume'].to_numpy() for (h, a), rows in sizes.groupby(
            ['Previous_Treatment', 'Cohort'])}
        if all(len(arms.get(key, [])) >= 3 for key in product(HISTORIES[:2], ACTIONS[:2])):
            comparisons[method] = {label: score(arms, HISTORIES[:2], ACTIONS[:2], log_scale)
                                   for label, log_scale in [('mean_log', True), ('arithmetic', False)]}
    return {'recipient_day_repeated_rows': int(baseline.duplicated(['Mouse', 'Day']).sum()),
            'within_recipient_measurement_rule': 'mean; min and max reported as sensitivity',
            'prespecified_history_and_suffix_pair': comparisons}


def evaluate(data, support):
    panel = post_treated(data)
    frame = panel.loc[panel['Day'].gt(0)]
    if frame.duplicated(['Mouse', 'Day']).any():
        raise ValueError('Repeated positive-day recipient values require an explicit measurement rule')
    start_counts = {(h, a): int(n) for (h, a), n in panel.groupby(
        ['Previous_Treatment', 'Cohort'])['Mouse'].nunique().items()}
    results, ranks = [], []
    for day, measured in frame.groupby('Day'):
        arms = {(h, a): cell['Volume'].to_numpy() for (h, a), cell in measured.groupby(
            ['Previous_Treatment', 'Cohort'])}
        for hp, ap in product(combinations(HISTORIES, 2), combinations(ACTIONS, 2)):
            labels = list(product(hp, ap))
            counts = [len(arms.get(key, [])) for key in labels]
            if min(counts) < 3:
                continue
            log_result = score(arms, hp, ap, True)
            raw_result = score(arms, hp, ap, False)
            same_orientation = np.sign(log_result['history_contrasts'][0]['mean_difference']) == np.sign(
                raw_result['history_contrasts'][0]['mean_difference'])
            results.append({'day': float(day), 'histories': list(hp), 'suffixes': list(ap),
                            'observed': counts, 'enrolled': [start_counts[key] for key in labels],
                            'mean_log': log_result, 'arithmetic': raw_result,
                            'both_scales_robust_reversal': bool(same_orientation and log_result[
                                'reversal_after_any_one_mouse_per_arm'] and raw_result[
                                'reversal_after_any_one_mouse_per_arm'])})
        if min(len(arms.get(key, [])) for key in product(HISTORIES, ACTIONS)) >= 3:
            singular = {}
            for log_scale, name in [(True, 'mean_log'), (False, 'arithmetic')]:
                matrix = np.array([[measure(arms[h, a], log_scale)[0] for a in ACTIONS] for h in HISTORIES])
                singular[name] = np.linalg.svd(matrix - matrix.mean(0), compute_uv=False)[:2].tolist()
            ranks.append({'day': float(day), 'singular_values': singular})
    primary = [row for row in results if row['histories'] == list(HISTORIES[:2]) and
               row['suffixes'] == list(ACTIONS[:2]) and row['day'] == support['primary_day']]
    assert len(primary) == int(support['primary_day'] is not None)
    return {'assay': 'P1040 whole recipients', 'on_regimen_days': [0, 77],
            'primary': primary[0] if primary else None, 'enrollment_balance': enrollment_order(panel),
            'full_rectangle_rank': ranks,
            'n_available_rectangles_by_day': len(results), 'rectangles': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data, meta = load_source(args.source)
    result = evaluate(data, coverage(data, meta))
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
