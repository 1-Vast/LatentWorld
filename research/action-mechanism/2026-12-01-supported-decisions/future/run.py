"""R8 paired population expression forecasting on frozen archive components."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
INPUTS = {
    'cuomo': RESEARCH / 'v5/causal_queries/cuomo_means.npz',
    'jerber': RESEARCH / 'v5/r6_iterations/future/jerber_means.npz',
    'donors': RESEARCH / 'v4/r3_followup/observational/evidence/observed_summary.json',
}


def data_folds():
    with np.load(INPUTS['cuomo'], allow_pickle=False) as data:
        cuomo = {k: data[k] for k in data.files}
    valid = (cuomo['cells'] >= 10).all(axis=1)
    yield 'Cuomo', 'frozen', cuomo['mean'], cuomo['unit'], np.arange(4), (
        valid & (cuomo['split'] == 'train'), valid & (cuomo['split'] == 'test'),
    )

    with np.load(INPUTS['jerber'], allow_pickle=False) as data:
        jerber = {k: data[k] for k in data.files}
    records = json.loads(INPUTS['donors'].read_text(encoding='utf-8'))['records']
    cuomo_codes = {record['donor_id'] for record in records}
    jerber_codes = [re.fullmatch(r'HPSI\d+i-([a-z]{4})_\d+', key, re.I)[1].lower()
                    for key in jerber['donor']]
    valid = (jerber['counts'] >= 10).all(axis=1) & ~np.isin(jerber_codes, sorted(cuomo_codes))
    for group in np.unique(jerber['unit'][valid]):
        test = jerber['unit'] == group
        yield 'Jerber', group, jerber['mean'], jerber['unit'], jerber['days'], (valid & ~test, valid & test)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scored(predictions, target, units):
    result = {}
    for arm, value in predictions.items():
        error = np.sqrt(np.mean((value - target) ** 2, axis=1))
        groups = {unit: float(error[units == unit].mean()) for unit in np.unique(units)}
        result[arm] = {'macro': float(np.mean(list(groups.values()))), 'component': groups}
    return result


def centered(x, query):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .05) * np.sqrt(x.shape[-1])
    return (x - center) / scale, (query - center) / scale


def linear_kernel(x, q):
    return x @ x.T, q @ x.T


def rbf_kernel(x, q):
    train_distance = np.maximum((x*x).sum(1)[:, None] + (x*x).sum(1) - 2*x @ x.T, 0.)
    pair_distances = train_distance[np.triu_indices(len(x), 1)]
    bandwidth = np.median(pair_distances[pair_distances > 0])
    test_distance = np.maximum((q*q).sum(1)[:, None] + (x*x).sum(1) - 2*q @ x.T, 0.)
    return np.exp(-train_distance/bandwidth), np.exp(-test_distance/bandwidth)


def fit_reader(train, test, y):
    means = train.mean(axis=0)
    train = train - means[None, :] - means[:, None] + means.mean()
    test = test - means[None, :] - test.mean(axis=1)[:, None] + means.mean()
    target_center = y.mean(axis=0)
    return test @ np.linalg.solve(train + np.eye(len(train)), y - target_center) + target_center


def supervised_reader(x, y, q, kernel):
    return fit_reader(*kernel(*centered(x, q)), y)


def known_phase(mean, days, train, test):
    x, y = mean[train, -2], mean[train, -1]
    q = mean[test, -2]
    arms = {'persistence': q, 'phase_mean': np.broadcast_to(y.mean(0), q.shape),
            'mean_shift': q + (y-x).mean(0)}
    for name, kernel in [('ridge', linear_kernel), ('krr', rbf_kernel)]:
        arms['rna_'+name] = supervised_reader(x, y, q, kernel)
        arms['rna_residual_'+name] = q + supervised_reader(x, y-x, q, kernel)
    return arms, {}


def strict_tail(mean, days, train, test):
    history = mean[train, :-1]
    query = mean[test, -2]
    reference = history.mean(axis=0)
    offset = history - reference
    dt = np.diff(days).astype(float)
    outgoing = (np.diff(offset, axis=1) / dt[None, :-1, None]).reshape(-1, offset.shape[-1])
    incoming = offset[:, :-1].reshape(outgoing.shape)
    query_offset = query - reference[-1]
    energy = np.sum(incoming**2, axis=0)
    cross = np.sum(incoming*outgoing, axis=0)
    global_slope = np.clip(cross.sum()/energy.sum(), -1/dt[:-1].max(), 0.)
    penalty = np.median(energy)
    diagonal = np.clip((cross + penalty*global_slope)/(energy + penalty), -1/dt[:-1].max(), 0.)
    drift = (reference[-1] - reference[-2]) / dt[-2] * dt[-1]
    corrections = {
        'persistence': np.zeros_like(query_offset),
        'scalar': query_offset * global_slope * dt[-1],
        'diagonal': query_offset * diagonal * dt[-1],
        'offset_krr': supervised_reader(incoming, outgoing, query_offset, rbf_kernel) * dt[-1],
    }
    arms = {name: query + correction for name, correction in corrections.items()}
    arms.update({name + '_latest_drift': value + drift for name, value in list(arms.items())})
    return arms, {'global_rate': float(global_slope), 'penalty': float(penalty)}


def reference_rules(references, days, horizon):
    duration = np.diff(days).astype(float)
    rates = np.diff(references, axis=0) / duration[:, None]
    latest = rates[-1] * horizon
    if len(rates) < 2:
        return {'persistence': np.zeros_like(latest), 'linear': latest}, {
            'cosine_weight': None, 'saturating_weight': None,
        }
    first, second = rates[-2:]
    positive_alignment = max(0., float(first @ second))
    cosine = positive_alignment / (np.linalg.norm(first)*np.linalg.norm(second))
    power = horizon / duration[-1]
    factor = np.clip(positive_alignment / (first @ first), 0., 1.) ** power
    return {
        'persistence': np.zeros_like(latest),
        'linear': latest,
        'cosine_gated': latest*cosine,
        'saturating': latest*factor,
    }, {'cosine_weight': float(cosine), 'saturating_weight': float(factor)}


def gated_tail(mean, days, train, test):
    states, _ = strict_tail(mean, days, train, test)
    rules, diagnostic = reference_rules(mean[train, :-1].mean(0), days[:-1], days[-1]-days[-2])
    predictions = {}
    for reader in ('persistence', 'scalar'):
        for name, change in rules.items():
            predictions[reader + '_' + name] = states[reader] + change
    predictions['agreement_checked_policy'] = predictions.get(
        'persistence_cosine_gated', predictions['persistence_persistence'],
    )
    return predictions, diagnostic


def history_reader(mean, days, train, test, unit):
    current, earlier, target = mean[train, -2], mean[train, -3], mean[train, -1]
    query, history = mean[test, -2], mean[test, -3]
    gap = days[-2] - days[-3]
    currents = rbf_kernel(*centered(current, query))
    base = {'direct': target, 'residual': target-current}

    def predict(past):
        states = {}
        history_blocks = {
            'history_level': rbf_kernel(*centered(earlier, past)),
            'history_delta': rbf_kernel(*centered((current-earlier)/gap, (query-past)/gap)),
        }
        for case, (left, right) in history_blocks.items():
            for arm, y in base.items():
                skip = query if arm == 'residual' else 0.
                states[case+'_'+arm] = skip + fit_reader((left+currents[0])/2, (right+currents[1])/2, y)
        return states

    match = predict(history)
    arms = {**match, 'mean_shift': query + (target-current).mean(0)}
    for arm, y in base.items():
        skip = query if arm == 'residual' else 0.
        arms['current_'+arm] = skip + fit_reader(*currents, y)
    rng = np.random.default_rng(1729)
    strata = [np.flatnonzero(unit[test] == label) for label in np.unique(unit[test])]
    null = {name: {label: [] for label in np.unique(unit[test])} for name in match}
    for _ in range(128):
        permutation = np.arange(len(query))
        for group in strata:
            order = rng.permutation(group)
            permutation[order] = np.roll(order, 1)
        shuffled = scored(predict(history[permutation]), mean[test, -1], unit[test])
        for name, errors in shuffled.items():
            for label, value in errors['component'].items():
                null[name][label].append(value)
    return arms, {name: {label: np.quantile(scores, [.025, .5, .975]).tolist()
                         for label, scores in labels.items()} for name, labels in null.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', type=int, choices=tuple(ROUNDS))
    args = parser.parse_args()
    reader, allowed_training_target = ROUNDS[args.round]
    results = []
    for study, fold, mean, unit, days, (train, test) in data_folds():
        args_for_reader = (days, train, test, unit) if args.round == 4 else (days, train, test)
        prediction, detail = reader(mean, *args_for_reader)
        poison = mean.copy()
        poison[test, -1] = 1e8
        if not allowed_training_target:
            poison[:, -1] = 1e8
        replay, _ = reader(poison, *args_for_reader)
        for name in prediction:
            np.testing.assert_array_equal(prediction[name], replay[name])
        results.append({'study': study, 'fold': fold, 'n_train': int(train.sum()), 'n_test': int(test.sum()),
                        'target_labels_poisoned': 'test' if allowed_training_target else 'all',
                        'poison_max_difference': 0., 'diagnostics': detail,
                        'scores': scored(prediction, mean[test, -1], unit[test])})
    result = {'round': args.round, 'inputs_sha256': {kind: digest(path) for kind, path in INPUTS.items()},
              'source_sha256': digest(Path(__file__)), 'numpy_version': np.__version__, 'results': results}
    (HERE / f'round-{args.round}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for fold in results:
        print(fold['study'], fold['fold'], fold['n_train'], fold['n_test'],
              {arm: round(score['macro'], 5) for arm, score in fold['scores'].items()})


ROUNDS = {1: (known_phase, True), 2: (strict_tail, False), 3: (gated_tail, False),
          4: (history_reader, True)}


if __name__ == '__main__':
    main()
