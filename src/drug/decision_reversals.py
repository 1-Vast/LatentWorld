"""Score reversals in repeat-supported action preferences of held-out populations."""
from collections import Counter

import numpy as np


def _winner(scores, atol):
    if not np.isfinite(scores).all():
        return None
    winners = np.flatnonzero(scores.max() - scores <= atol)
    return int(winners[0]) if len(winners) == 1 else None


def _confirmed_winner(row, atol):
    winner = _winner(row['truth'], atol)
    repeats = row['repeats']
    if winner is not None and repeats is not None and len(repeats) >= 2:
        if all(_winner(rep, atol) == winner for rep in repeats):
            return winner
    return None


def _case_key(ref):
    if not isinstance(ref, (list, tuple)) or len(ref) != 2 or not all(isinstance(x, str) for x in ref):
        raise ValueError('each reversal case reference must be [unit, case]')
    return tuple(ref)


def decision_reversals(rows, pairs, names, atol):
    """Pairs must come from the same fold. Compare one decision policy per side."""
    if not isinstance(pairs, list):
        raise ValueError('reversal_pairs must be a list of case pairs')
    indexed = {(r['unit'], r['case']): r for r in rows}
    confirmed = {key: _confirmed_winner(row, atol) for key, row in indexed.items()}
    seen, units, details = set(), set(), []
    skipped = Counter()
    totals = {n: dict(pairs=0, contrast_direction_correct=0, strict_reversals=0,
                      both_menu_winners=0) for n in names}
    matched = {n: counts.copy() for n, counts in totals.items()}
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError('each reversal pair must have two case references')
        left_key, right_key = map(_case_key, pair)
        identity = frozenset((left_key, right_key))
        if identity in seen or left_key[0] == right_key[0]:
            raise ValueError('reversal pairs must be unique and compare distinct units')
        seen.add(identity)
        if left_key not in indexed or right_key not in indexed:
            raise ValueError('reversal pair refers to an unknown test case')
        left, right = indexed[left_key], indexed[right_key]
        if any(left[k] != right[k] for k in ('protocol', 'context', 'actions')):
            raise ValueError('reversal pairs require the same first protocol, context and action menu')
        a, b = confirmed[left_key], confirmed[right_key]
        if a is None or b is None:
            skipped['unconfirmed_winner'] += 1
            continue
        if a == b:
            skipped['same_winner'] += 1
            continue
        units.update((left_key[0], right_key[0]))
        scored = {}
        for name in names:
            x, y = left['pred'].get(name), right['pred'].get(name)
            # Multiple replacements in two cases need an explicit joint pairing.
            if x is None or y is None or len(x) != 1 or len(y) != 1:
                continue
            x, y = x[0], y[0]
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                continue
            lx, ry = float(x[a] - x[b]), float(y[a] - y[b])
            scored[name] = dict(pairs=1, contrast_direction_correct=int(lx - ry > atol),
                                strict_reversals=int(lx > atol and ry < -atol),
                                both_menu_winners=int(_winner(x, atol) == a and _winner(y, atol) == b))
        for name, measures in scored.items():
            for k, v in measures.items():
                totals[name][k] += v
                if len(scored) == len(names):
                    matched[name][k] += v
        details.append(dict(left=left_key, right=right_key, winners=[left['actions'][a], left['actions'][b]],
                            scores=scored))
    return dict(specified_pairs=len(pairs), repeat_supported_pairs=len(details), units=len(units),
                excluded=dict(skipped), methods=totals, all_methods_matched=matched, records=details)
