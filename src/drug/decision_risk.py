"""Held-out menu regret, including the cost of choices in the worst fifth."""
from collections import Counter, defaultdict
from math import fsum, isfinite
from numbers import Real

import numpy as np


def decision_risk(rows, names, threshold, tie_atol):
    """Score matched cases in utility space, with equal weight per independent unit."""
    if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
            or not isfinite(threshold) or threshold < 0):
        raise ValueError('severe regret threshold must be a finite nonnegative number')
    counts = Counter(row['unit'] for row in rows)
    result = dict(cases=len(rows), units=len(counts), severe_threshold=float(threshold), methods={})
    for name in names:
        if not rows:
            result['methods'][name] = None
            continue
        # Each action has one observed regret per case even across multiple draws.
        mass = defaultdict(float)
        for row in rows:
            scores = row['pred'][name]
            top = abs(scores - scores.max(axis=1, keepdims=True)) <= tie_atol
            probability = (top / top.sum(axis=1, keepdims=True)).mean(axis=0)
            case_weight = 1. / (len(counts) * counts[row['unit']])
            regret = row['truth'].max() - row['truth']
            for index in np.flatnonzero(probability):
                mass[float(regret[index])] += case_weight * float(probability[index])

        # Split the boundary atom when its weight straddles the worst 20%.
        remaining, tail_sum = .2, 0.
        for loss in sorted(mass, reverse=True):
            included = min(remaining, mass[loss])
            tail_sum += included * loss
            remaining -= included
            if remaining <= 0.:
                break
        result['methods'][name] = dict(
            worst_20pct_mean_regret=tail_sum / .2,
            severe_rate=fsum(weight for loss, weight in mass.items() if loss > threshold),
            max_regret=max(mass),
            mean_regret=fsum(loss * weight for loss, weight in mass.items()))
    return result
