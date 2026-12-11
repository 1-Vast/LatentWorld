"""Score transfer and reset priors on the portable matched-control data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PENALTY = 1.
MIN_SD = .05


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_operator(history):
    incoming = history[:, :-1]
    scale = np.maximum(incoming.std(axis=(0, 1)), MIN_SD)
    change = np.diff(history, axis=1)
    state = ((incoming - incoming.mean(axis=0)) / scale).reshape(-1, history.shape[-1])
    response = ((change - change.mean(axis=0)) / scale).reshape(state.shape)
    gram = state.T @ state / len(state)
    return np.linalg.solve(gram + PENALTY*np.eye(gram.shape[0]), state.T @ response / len(state))


def adapt(source, outcome, dose, train, test, prior):
    mean = source[train].mean(axis=0)
    scale = np.maximum(source[train].std(axis=0), MIN_SD)
    state = (source - mean) / scale
    dose = np.log(dose)
    dose = (dose - dose[train].mean()) / dose[train].std()
    nuisance = np.column_stack([np.ones(len(dose)), dose])
    train_x = state[train]
    train_u = nuisance[train]
    train_y = (outcome[train] - source[train])/scale
    projection, _ = np.linalg.qr(train_u, mode='reduced')
    train_x_residual = train_x - projection@(projection.T@train_x)
    train_y_residual = train_y - projection@(projection.T@train_y)
    gram = train_x_residual.T@train_x_residual / len(train_x)
    association = train_x_residual.T@train_y_residual / len(train_x)
    ridge = gram + PENALTY*np.eye(gram.shape[0])
    inherited = np.linalg.solve(ridge, association + PENALTY*prior)
    reset = np.linalg.solve(ridge, association)
    coefficients = {'inherited': inherited, 'reset': reset, 'dose_only': np.zeros_like(reset)}
    prediction = {'zero_effect': np.zeros_like(source[test])}
    for name, state_coef in coefficients.items():
        nuisance_coef = np.linalg.lstsq(train_u, train_y - train_x@state_coef, rcond=None)[0]
        prediction[name] = (state[test]@state_coef + nuisance[test]@nuisance_coef)*scale
    return prediction, {
        'inherited_frobenius': float(np.linalg.norm(inherited)),
        'reset_frobenius': float(np.linalg.norm(reset)),
        'distance_between_fits': float(np.linalg.norm(inherited-reset)),
        'distance_inherited_from_cuomo_prior': float(np.linalg.norm(inherited-prior)),
        'distance_reset_from_cuomo_prior': float(np.linalg.norm(reset-prior)),
    }


def score_fold(data, prior, held, target_repeat):
    source, target, dose, drug, repeat = (data[k] for k in ('source', 'target', 'dose', 'drug', 'repeat'))
    test = (drug == held) & (repeat == target_repeat)
    train = (drug != held) & (repeat != target_repeat)
    if (train.sum(), test.sum()) != (120, 12):
        raise ValueError('Drug or replicate holdout membership changed')
    predictions, coefficients = adapt(source, target, dose, train, test, prior)
    poisoned = target.copy()
    poisoned[~train] = 1e8
    replay, _ = adapt(source, poisoned, dose, train, test, prior)
    null_replay, _ = adapt(source, target, dose, train, test, np.zeros_like(prior))
    np.testing.assert_array_equal(null_replay['inherited'], null_replay['reset'])
    true_effect = target[test] - source[test]
    rmse = {}
    for arm, value in predictions.items():
        np.testing.assert_array_equal(value, replay[arm])
        rmse[arm] = np.sqrt(np.mean((value-true_effect)**2, axis=1))
    return {'held_drug_index': int(held), 'target_repeat': int(target_repeat+1),
            'training_wells': int(train.sum()), 'test_wells': int(test.sum()),
            'rmse': {arm: float(errors.mean()) for arm, errors in rmse.items()},
            'by_line': {int(line): {arm: float(errors[data['line'][test] == line].mean())
                                    for arm, errors in rmse.items()}
                        for line in np.unique(data['line'][test])}, **coefficients}


def score(data):
    prior = source_operator(data['cuomo'])
    rows = [score_fold(data, prior, held, repeat)
            for repeat in np.unique(data['repeat']) for held in np.unique(data['drug'])]
    by_drug = {}
    for drug in np.unique(data['drug']):
        arms = [fold['rmse'] for fold in rows if fold['held_drug_index'] == drug]
        by_drug[int(drug)] = {method: float(np.mean([arm[method] for arm in arms])) for method in arms[0]}
    macro = {arm: float(np.mean([scores[arm] for scores in by_drug.values()])) for arm in rows[0]['rmse']}
    by_repeat = {
        str(repeat): {arm: float(np.mean([row['rmse'][arm] for row in rows if row['target_repeat'] == repeat]))
                      for arm in macro} for repeat in (1, 2)
    }
    return {'prior_frobenius': float(np.linalg.norm(prior)), 'fold_scores': rows,
            'paired_drug_scores': by_drug, 'drug_macro_RMSE': macro, 'by_target_repeat': by_repeat,
            'target_poison_max_prediction_difference': 0.,
            'zero_prior_inherited_equals_reset': True,
            'inherited_rmse_lower_drugs': sum(pair['inherited'] < pair['reset'] for pair in by_drug.values())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--aggregate', type=Path, default=HERE/'aggregate.npz')
    cli.add_argument('--out', type=Path, default=HERE)
    args = cli.parse_args()
    with np.load(args.aggregate, allow_pickle=False) as archive:
        result = score(archive)
    result.update(aggregate_sha256=digest(args.aggregate), source_sha256=digest(Path(__file__)),
                  numpy_version=np.__version__, penalty=PENALTY, minimum_standard_deviation=MIN_SD)
    path = args.out/'results.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    folds = [dict(**row['rmse'], **{key: value for key, value in row.items() if key not in ('rmse', 'by_line')})
             for row in result['fold_scores']]
    with (args.out/'folds.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(folds[0]))
        writer.writeheader()
        writer.writerows(folds)
    print(json.dumps(result['drug_macro_RMSE'], indent=2))


if __name__ == '__main__':
    main()
