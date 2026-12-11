"""Test masked sign supervision on measured population forecasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1]/'2026-12-01-predictive-state/panel.npz'
SEEDS = (7, 17, 29, 43, 71, 97, 113, 131)
RIDGE = 1.


def reference_features(source, query):
    center = source.mean(0)
    scale = np.maximum(source.std(0), .05)
    return tuple(np.column_stack((np.ones(len(array)), (array-center)/scale)) for array in (source, query))


def fits(x, q, rows, response, weak_x, weak_gene, signs, weight=1.):
    feature, p = x.shape[1], response.shape[1]
    shrink = np.eye(feature)*RIDGE
    shrink[0, 0] = 0.
    beta = np.linalg.solve(x[rows].T@x[rows]/len(rows)+shrink, x[rows].T@response/len(rows))
    if len(signs) == 0 or weight == 0:
        return q@beta
    # Output units and margin width come from only fully quantified rows.
    margin = .25*np.maximum(np.sqrt(np.mean(response**2, axis=0)), .01)

    def objective(theta):
        matrix = theta.reshape(feature, p)
        exact = x[rows]@matrix - response
        outputs = np.sum(weak_x*matrix[:, weak_gene].T, axis=1)
        violations = np.maximum(margin[weak_gene] - signs*outputs, 0.)
        loss = (np.sum(exact**2)/len(rows) + RIDGE*np.sum(matrix[1:]**2)
                + weight*p*np.mean(violations**2))/2
        grad = x[rows].T@exact/len(rows) + shrink@matrix
        weak_gradient = -(weight*p/len(signs))*weak_x*(violations*signs)[:, None]
        np.add.at(grad.T, weak_gene, weak_gradient)
        return loss, grad.ravel()

    solved = minimize(objective, beta.ravel(), jac=True, method='L-BFGS-B', options={'maxiter': 1000, 'ftol': 1e-12})
    if not solved.success:
        raise RuntimeError(solved.message)
    return q@solved.x.reshape(feature, p)


def direction_packet(change, rows, mask):
    i, j = np.where(mask)
    signs = np.sign(change[i, j])
    supplied = signs != 0
    return change[rows], i[supplied], j[supplied], signs[supplied]


def endpoints(panel, protocol):
    mask = panel['labels'] == 'train'
    stage = 0 if protocol == 'strict' else 1
    observed = panel['means'][mask]
    query = panel['means'][~mask, 1]
    return (observed[:, stage], observed[:, stage+1] - observed[:, stage], query,
            panel['means'][~mask, 2], panel['experiment'][~mask])


def quality_scores(query, forecast, target, groups):
    predicted_change, true_change = forecast-query, target-query
    numerator = np.sum(predicted_change*true_change, axis=1)
    denominator = np.linalg.norm(predicted_change, axis=1)*np.linalg.norm(true_change, axis=1)
    cosine = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return {
        group: {'rmse': float(np.mean(np.sqrt(np.mean((forecast[groups == group]-target[groups == group])**2, axis=1)))),
                'cosine': float(np.mean(cosine[groups == group])) if np.all(np.isfinite(cosine[groups == group])) else None}
        for group in np.unique(groups)
    }


def compare(panel, experiment, protocol, seed):
    source, change, query, target, groups = endpoints(panel, protocol)
    x, q = reference_features(source, query)
    rng = np.random.default_rng(seed)
    rows = rng.permutation(len(x))[:8]
    mask = np.argsort(rng.random(change.shape), axis=1)[:, :4]
    provided = np.zeros_like(change, dtype=bool)
    np.put_along_axis(provided, mask, True, axis=1)
    provided[rows] = False
    response, weak_row, weak_gene, signs = direction_packet(change, rows, provided)
    inaccessible = ~provided
    inaccessible[rows] = False
    poisoned = change.copy()
    poisoned[inaccessible] = 1e8
    altered = direction_packet(poisoned, rows, provided)
    for original, replay in zip((response, weak_row, weak_gene, signs), altered, strict=True):
        np.testing.assert_array_equal(original, replay)
    xweak = x[weak_row]
    clean = fits(x, q, rows, response, xweak, weak_gene, signs)
    np.testing.assert_array_equal(clean, fits(x, q, rows, altered[0], x[altered[1]], altered[2], altered[3]))
    arms = {
        'persistence': query,
        'mean_shift': query+response.mean(0),
        'quantitative_only': query+fits(x, q, rows, response, xweak, weak_gene, signs, weight=0.),
        'partial_sign': query+clean,
        'mixed_sign': query+fits(x, q, rows, response, xweak, weak_gene, rng.permutation(signs)),
        'all_quantitative': query+fits(x, q, np.arange(len(x)), change, xweak, weak_gene, signs, weight=0.),
    }
    altered_panel = dict(panel, means=panel['means'].copy())
    forbidden = np.ones(len(panel['labels']), dtype=bool) if protocol == 'strict' else panel['labels'] != 'train'
    altered_panel['means'][forbidden, 2] = 1e8
    repeat_source, repeat_change, repeat_query, _, _ = endpoints(altered_panel, protocol)
    for original, replay in zip((source, change, query), (repeat_source, repeat_change, repeat_query), strict=True):
        np.testing.assert_array_equal(original, replay)
    if experiment >= 2:
        shuffled = signs.copy()
        for gene in np.unique(weak_gene):
            group = weak_gene == gene
            shuffled[group] = rng.permutation(signs[group])
        arms['gene_shuffle'] = query+fits(x, q, rows, response, xweak, weak_gene, shuffled)
        arms['mean_sign'] = query+fits(x[:, :1], q[:, :1], rows, response,
                                      xweak[:, :1], weak_gene, signs)
    diagnostics = {
        'numeric_rows': len(rows), 'weak_coordinates': len(signs), 'hidden_numeric_mutation_invariant': True,
        'test_target_mutation_invariant': True,
    }
    if experiment >= 3:
        stage = 0 if protocol == 'strict' else 1
        measured = panel['draws'][panel['labels']=='train', stage:stage+2].astype(float)
        difference = measured[:, 1] - measured[:, 0]
        sign_a = np.sign(difference[:, :8].mean(1))
        sign_b = np.sign(difference[:, 8:].mean(1))
        reliable = provided & (sign_a == sign_b) & (sign_a != 0)
        equally_covered = np.zeros_like(provided)
        for gene in range(len(sign_a.T)):
            choices = np.flatnonzero(provided[:, gene] & (sign_a[:, gene] != 0))
            equally_covered[rng.choice(choices, int(reliable[:, gene].sum()), replace=False), gene] = True
        for name, allowed in [('aliquot_sign', provided), ('replicated_sign', reliable),
                              ('coverage_matched_sign', equally_covered)]:
            i, j = np.where(allowed & (sign_a != 0))
            s = sign_a[i, j]
            arms[name] = query+fits(x, q, rows, response, x[i], j, s)
            diagnostics[name] = {'directions': len(s), 'agreement_with_full_measured_sign':
                                 float(np.mean(np.sign(change[i, j]) == s))}
    if experiment >= 4:
        i, j = np.where(reliable)
        s = sign_a[i, j]
        swapped = np.arange(len(q))
        for group in np.unique(groups):
            positions = np.flatnonzero(groups == group)
            swapped[positions] = np.roll(positions, 1)
        fitted_change = fits(x, np.concatenate((q, x, q[swapped])), rows, response, x[i], j, s)
        actual, training, swapped = np.split(fitted_change, [len(q), len(q)+len(x)])
        arms['replicated_centered'] = query + actual - training.mean(0)
        arms['replicated_swapped_source'] = query + swapped
        arms['replicated_mean_only'] = query + fits(x[:, :1], q[:, :1], rows, response, x[i, :1], j, s)
    return {key: quality_scores(query, value, target, groups) for key, value in arms.items()}, diagnostics


def direct_krr(train, query, target):
    distances = np.sum((train[:, None]-train[None, :])**2, axis=-1)
    distances_query = np.sum((query[:, None]-train[None, :])**2, axis=-1)
    bandwidth = np.median(distances[distances > 0])
    gram = np.exp(-distances/bandwidth)
    cross = np.exp(-distances_query/bandwidth)
    mean_row = gram.mean(0)
    centered_gram = gram - mean_row[None, :] - mean_row[:, None] + mean_row.mean()
    centered_cross = cross - mean_row[None, :] - cross.mean(1)[:, None] + mean_row.mean()
    center = target.mean(0)
    return center + centered_cross@np.linalg.solve(centered_gram+np.eye(len(train)), target-center)


def budgets(panel, experiment, protocol, seed):
    source, change, query, target, groups = endpoints(panel, protocol)
    x, q = reference_features(source, query)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    mask_columns = np.argsort(rng.random(change.shape), axis=1)[:, :4]
    allowed = np.zeros_like(change, dtype=bool)
    np.put_along_axis(allowed, mask_columns, True, axis=1)
    stage = 0 if protocol == 'strict' else 1
    draws = panel['draws'][panel['labels']=='train', stage:stage+2].astype(float)
    differences = draws[:, 1]-draws[:, 0]
    first = np.sign(differences[:, :8].mean(1))
    second = np.sign(differences[:, 8:].mean(1))
    stable = allowed & (first == second) & (first != 0)
    poisoned = dict(panel, means=panel['means'].copy())
    forbidden = np.ones(len(panel['labels']), dtype=bool) if protocol == 'strict' else panel['labels'] != 'train'
    poisoned['means'][forbidden, 2] = 1e8
    altered_source, altered_change, altered_query, _, _ = endpoints(poisoned, protocol)
    for original, altered in zip((source, change, query), (altered_source, altered_change, altered_query), strict=True):
        np.testing.assert_array_equal(original, altered)
    arms = {'persistence': query,
            'all_quantitative': query+fits(x, q, np.arange(len(x)), change, x[:0], order[:0], order[:0])}
    diagnostics = {}
    for count in (4, 8, 16, 32):
        rows = order[:count]
        eligible = stable.copy()
        eligible[rows] = False
        i, j = np.where(eligible)
        sign = first[i, j]
        inherited = fits(x, q, rows, change[rows], x[i], j, sign)
        mutated = change.copy()
        mutated[order[count:]] = 1e8
        checked_prediction = fits(x, q, rows, mutated[rows], x[i], j, sign)
        np.testing.assert_array_equal(inherited, checked_prediction)
        arms[f'{count}_direction'] = query+inherited
        arms[f'{count}_quantitative'] = query+fits(x, q, rows, change[rows], x[i], j, sign, weight=0.)
        arms[f'{count}_direct_krr'] = direct_krr(x[rows, 1:], q[:, 1:], (source+change)[rows])
        arms[f'{count}_mean_shift'] = query+change[rows].mean(0)
        diagnostics[str(count)] = {'directions': len(sign), 'hidden_quantitative_mutation_invariant': True,
                                   'forbidden_target_mutation_invariant': True}
    return {key: quality_scores(query, value, target, groups) for key, value in arms.items()}, diagnostics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('round', type=int, choices=ROUNDS)
    args = cli.parse_args()
    with np.load(PANEL, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    records, macros = [], {}
    for protocol in ('strict', 'known'):
        rows = [ROUNDS[args.round](data, args.round, protocol, seed) for seed in SEEDS]
        for seed, (scores, diagnostic) in zip(SEEDS, rows, strict=True):
            records.append({'protocol': protocol, 'seed': seed, 'scores': scores, 'diagnostics': diagnostic})
        macros[protocol] = {arm: float(np.mean([each[0][arm][group]['rmse'] for each in rows
                                              for group in each[0][arm]])) for arm in rows[0][0]}
    result = {'round': args.round, 'panel_sha256': hashlib.sha256(PANEL.read_bytes()).hexdigest(),
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'rmse_macro': macros, 'records': records}
    (HERE/f'round-{args.round}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(macros, indent=2))


ROUNDS = {1: compare, 2: compare, 3: compare, 4: compare, 5: budgets}


if __name__ == '__main__':
    main()
