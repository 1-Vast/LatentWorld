"""Offline evaluation of candidate actions against measured functional outcomes."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .decision_reversals import decision_reversals
from .decision_risk import decision_risk

TIE_ATOL = 1e-9


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def _array(values, count, name, *, multiple=False):
    # JSON null denotes a missing observation or prediction. Refuse other
    # nonnumeric values (including booleans) and nonfinite numeric inputs.
    raw = np.asarray(values, dtype=object)
    if multiple and raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != (2 if multiple else 1) or raw.shape[-1] != count or not raw.size:
        raise ValueError(f'{name} must have one value per action')
    for x in raw.flat:
        if x is not None and (isinstance(x, (bool, np.bool_)) or
                              not isinstance(x, (int, float, np.number)) or not np.isfinite(x)):
            raise ValueError(f'{name} must contain finite numbers or null')
    return raw.astype(float)


def _cases(records, sign, *, test):
    result = []
    seen = set()
    for row in records:
        unit = _label(row['unit'], 'unit')
        case = _label(row['case'], 'case')
        if (unit, case) in seen:
            raise ValueError(f'duplicate decision case {unit}/{case}')
        seen.add((unit, case))
        actions = row['actions']
        if not isinstance(actions, (list, tuple)) or len(actions) < (2 if test else 1):
            raise ValueError('require a candidate menu with at least two test actions or one train action')
        action_ids = [_label(x, 'action') for x in actions]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError('duplicate action in menu')
        order = np.argsort(action_ids)
        count = len(order)
        rec = dict(unit=unit, case=case, actions=tuple(action_ids[i] for i in order),
                   context=_label(row.get('common_context', 'all'), 'common_context'),
                   truth=sign * _array(row['observed'], count, 'observed')[order])
        if test:
            predicted = {}
            for name, values in row.get('predictions', {}).items():
                _label(name, 'method')
                if name == 'train_common':
                    raise ValueError('train_common is reserved for the training-only reference')
                predicted[name] = (None if values is None else
                                   sign * _array(values, count, name, multiple=True)[:, order])
            reps = row.get('repeats')
            rec.update(input_id=_label(row['input_id'], 'input_id'), protocol=_label(row['protocol'], 'protocol'),
                       pred=predicted, repeats=None if reps is None else
                       sign * _array(reps, count, 'repeats', multiple=True)[:, order])
        result.append(rec)
    return result


def _common(train):
    observations = defaultdict(lambda: defaultdict(list))
    for row in train:
        for action, value in zip(row['actions'], row['truth']):
            if np.isfinite(value):
                observations[row['context'], action][row['unit']].append(value)
    return {key: float(np.mean([np.mean(v) for v in units.values()]))
            for key, units in observations.items()}


def _score(truth, predictions):
    a, b = np.triu_indices(len(truth), 1)
    actual = truth[a] - truth[b]
    diff = predictions[:, a] - predictions[:, b]
    tops = abs(predictions - predictions.max(axis=1, keepdims=True)) <= TIE_ATOL
    weights = tops / tops.sum(axis=1, keepdims=True)
    pair_loss = np.where(abs(diff) <= TIE_ATOL, abs(actual) / 2,
                         np.where(actual * diff < 0, abs(actual), 0))
    return dict(menu_regret=float(np.mean(weights @ (truth.max() - truth))),
                menu_hit=float(np.mean(weights @ (abs(truth - truth.max()) <= TIE_ATOL))),
                pair_regret=float(pair_loss.mean()),
                contrast_rmse=float(np.sqrt(np.mean((diff - actual) ** 2, axis=1)).mean()))


def _macro(observations):
    units = defaultdict(list)
    for unit, scores in observations:
        units[unit].append(scores)
    if not units:
        return None
    first = next(iter(units.values()))[0]
    return {k: float(np.mean([np.mean([v[k] for v in vv]) for vv in units.values()]))
            for k in first}


def _floor(rows):
    if not rows:
        return dict(menu_regret=None, input_menu_groups=0, groups_with_multiple_units=0)
    counts = Counter(r['unit'] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r['input_id'], r['protocol'], r['context'], r['actions']].append(r)
    total = 0.
    shared = 0
    for members in groups.values():
        # Menu choices must be identical for equal available input. Weight each
        # independent unit equally even when it spans several cases or groups.
        losses = [(r['truth'].max() - r['truth']) / counts[r['unit']] for r in members]
        total += np.sum(losses, axis=0).min()
        shared += len({r['unit'] for r in members}) > 1
    return dict(menu_regret=float(total / len(counts)), input_menu_groups=len(groups),
                groups_with_multiple_units=shared)


def _regret_changes(rows, method):
    """Split case-level regret changes before averaging within independent units."""
    changes = []
    for row in rows:
        baseline = row['scores']['train_common']['menu_regret']
        gain = baseline - row['scores'][method]['menu_regret']
        changes.append((row['unit'], dict(regret_reduced=max(gain, 0.),
                                          regret_added=max(-gain, 0.))))
    return _macro(changes)


def evaluate_decisions(panel):
    """Score precomputed functional predictions; see docs/DECISION_EVALUATION.md."""
    direction = panel['direction']
    if direction not in ('maximize', 'minimize'):
        raise ValueError('direction must be maximize or minimize')
    unit_label = _label(panel['unit_label'], 'unit_label')
    outcome_unit = _label(panel['outcome_unit'], 'outcome_unit')
    sign = 1 if direction == 'maximize' else -1
    train = _cases(panel['train'], sign, test=False)
    test = _cases(panel['test'], sign, test=True)
    if not test:
        raise ValueError('test must contain held-out decision cases')
    if {r['unit'] for r in train} & {r['unit'] for r in test}:
        raise ValueError('independent units must be disjoint across train and test')
    common = _common(train)
    metrics = {}
    repeats = []
    details = []
    complete = []
    names = sorted({'train_common'} | {m for r in test for m in r['pred']})
    for r in test:
        truth = r['truth']
        base = np.array([common.get((r['context'], a), np.nan) for a in r['actions']])[None]
        r['pred']['train_common'] = base
        valid = bool(np.isfinite(truth).all())
        if valid:
            complete.append(r)
        scores = {}
        for name, p in r['pred'].items():
            if valid and p is not None and np.isfinite(p).all():
                scores[name] = _score(truth, p)
        r['scores'] = scores
        usable = [] if r['repeats'] is None else [rep for rep in r['repeats'] if np.isfinite(rep).all()]
        agreement = None
        if len(usable) >= 2:
            tops = [abs(rep - rep.max()) <= TIE_ATOL for rep in usable]
            agreement = float(np.mean([np.count_nonzero(u & v) / (u.sum() * v.sum())
                                       for u, v in combinations(tops, 2)]))
            # Select on one replicate and measure its shortfall on a distinct replicate.
            # Both orders count, so storage order has no effect.
            cross_regret = np.mean([(rep.max() - rep[picked]).mean()
                                    for i, picked in enumerate(tops)
                                    for j, rep in enumerate(usable) if i != j])
            repeats.append((r['unit'], dict(top_agreement=agreement,
                                            cross_repeat_menu_regret=float(cross_regret))))
        details.append(dict(unit=r['unit'], case=r['case'], actions=r['actions'], measured_complete=valid,
                            common_prediction=[float(sign*v) if np.isfinite(v) else None for v in base[0]],
                            scores=scores, complete_repeats=len(usable), repeat_top_agreement=agreement))
    def summarize(subset, method):
        return _macro((r['unit'], r['scores'][method]) for r in subset)

    for name in names:
        eligible = [r for r in complete if name in r['scores']]
        matched = [r for r in eligible if 'train_common' in r['scores']]
        metrics[name] = dict(cases=len(eligible), units=len({r['unit'] for r in eligible}),
                             scores=summarize(eligible, name), hindsight_floor=_floor(eligible),
                             matched_to_train_common=dict(cases=len(matched), units=len({r['unit'] for r in matched}),
                                 method=summarize(matched, name), train_common=summarize(matched, 'train_common'),
                                 regret_changes=_regret_changes(matched, name)))
    shared = [r for r in complete if all(name in r['scores'] for name in names)]
    result = dict(unit_label=unit_label, outcome_unit=outcome_unit, direction=direction, test_cases=len(test),
                test_units=len({r['unit'] for r in test}), measured_complete_cases=len(complete),
                hindsight_floor=_floor(complete), methods=metrics, records=details,
                all_methods_matched=dict(cases=len(shared), units=len({r['unit'] for r in shared}),
                    scores={name:summarize(shared, name) for name in names}, hindsight_floor=_floor(shared)),
                repeat_reliability=dict(cases=len(repeats), units=len({unit for unit,_ in repeats}),
                                        scores=_macro(repeats)))
    if 'reversal_pairs' in panel:
        result['reversal_pairs'] = decision_reversals(test, panel['reversal_pairs'], names, TIE_ATOL)
    if 'severe_regret_threshold' in panel:
        result['decision_risk'] = decision_risk(shared, names, panel['severe_regret_threshold'], TIE_ATOL)
    return result
