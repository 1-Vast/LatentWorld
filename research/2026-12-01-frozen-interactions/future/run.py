"""Probe static conditional RNA operators on held population futures."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
R8 = HERE.parents[1]/'2026-12-01-supported-decisions/future/run.py'
spec = importlib.util.spec_from_file_location('r8', R8)
r8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r8)
N_NULL = 64


def fit_problem(mean, days, train, test, known):
    phases = mean[train] if known else mean[train, :-1]
    time = days if known else days[:-1]
    centers = phases.mean(axis=0)
    standard = np.maximum(phases[:, :-1].std(axis=(0, 1)), .05)
    offsets = (phases-centers)/standard
    widths = np.diff(time)
    position = offsets[:, :-1].reshape(-1, len(standard))
    velocity = (np.diff(offsets, axis=1)/widths[None, :, None]).reshape(position.shape)
    source = mean[test, -2]
    current_reference = centers[-2] if known else centers[-1]
    reference_delta = centers[-1]-centers[-2] if known else np.zeros_like(standard)
    query = (source-current_reference)/standard
    static = offsets[:, :-1].reshape(position.shape)
    return static, position, velocity, query, source+reference_delta, standard, float(days[-1]-days[-2]), float(widths.max())


def static_conditional_operator(states):
    gram = states.T@states/len(states)
    precision = np.linalg.solve(gram+np.eye(states.shape[1]), np.eye(states.shape[1]))
    operator = -precision/np.diag(precision)[None, :]
    np.fill_diagonal(operator, 0.)
    return operator


def dynamic_off_diagonal(states, residual):
    n, p = states.shape
    inv_gram = np.linalg.solve(states.T@states/n+np.eye(p), np.eye(p))
    unrestricted = inv_gram@(states.T@residual/n)
    constrained = unrestricted - inv_gram*(np.diag(unrestricted)/np.diag(inv_gram))[None, :]
    np.testing.assert_allclose(np.diag(constrained), 0., atol=1e-12)
    return constrained


def global_gain(estimated, target):
    total = np.sum(estimated**2)
    return float(np.sum(estimated*target)/total) if total > 0 else 0.


def models(mean, days, train, test, known):
    static, x, v, q, base, scale, horizon, width = fit_problem(mean, days, train, test, known)
    energy = np.sum(x**2, axis=0)
    cross = np.sum(x*v, axis=0)
    scalar = np.clip(cross.sum()/energy.sum(), -1/width, 0.)
    penalty = max(np.median(energy), 1e-12)
    diagonal = np.clip((cross+penalty*scalar)/(energy+penalty), -1/width, 0.)
    error = v - x*diagonal
    operator = static_conditional_operator(static)
    gain = global_gain(x@operator, error)
    independent = dynamic_off_diagonal(x, error)
    arms = {'persistence': mean[test, -2], 'reference_only': base,
            'scalar': base + q*scalar*scale*horizon,
            'diagonal': base + q*diagonal*scale*horizon}
    arms['static_shared'] = arms['diagonal'] + q@operator*gain*scale*horizon
    arms['dynamic_independent'] = arms['diagonal'] + q@independent*scale*horizon
    rng = np.random.default_rng(1729)
    null = []
    for _ in range(N_NULL):
        permutation = rng.permutation(len(scale))
        permuted = operator[np.ix_(permutation, permutation)]
        alt_gain = global_gain(x@permuted, error)
        null.append(arms['diagonal'] + q@permuted*alt_gain*scale*horizon)
    return arms, null, {'static_gain': gain, 'scalar_rate': float(scalar),
                        'dynamic_matrix_l2': float(np.linalg.norm(independent)),
                        'static_matrix_l2': float(np.linalg.norm(operator))}


def match_amplitude(training_correction, query_correction, amplitude):
    size = np.linalg.norm(training_correction)
    return query_correction*(amplitude/size) if size > 0 else np.zeros_like(query_correction)


def amplitude_controls(mean, days, train, test, known):
    static, x, v, q, base, scale, horizon, width = fit_problem(mean, days, train, test, known)
    energy = np.sum(x*x, axis=0)
    cross = np.sum(x*v, axis=0)
    scalar = np.clip(cross.sum()/energy.sum(), -1/width, 0.)
    penalty = max(np.median(energy), 1e-12)
    diagonal = np.clip((cross+penalty*scalar)/(energy+penalty), -1/width, 0.)
    error = v-x*diagonal
    operator = static_conditional_operator(static)
    gain = global_gain(x@operator, error)
    amplitude = np.linalg.norm(x@operator*gain*scale)
    baseline = base+q*diagonal*scale*horizon
    diagonal_gain = np.sum(x*error, axis=0)/(energy+penalty)
    scalar_gain = global_gain(x, error)
    arms = {
        'persistence': mean[test, -2],
        'diagonal': baseline,
        'static_shared': baseline+q@operator*gain*scale*horizon,
        'matched_diagonal': baseline+match_amplitude(x*diagonal_gain*scale, q*diagonal_gain*scale, amplitude)*horizon,
        'matched_scalar': baseline+match_amplitude(x*scalar_gain*scale, q*scalar_gain*scale, amplitude)*horizon,
    }
    if not known:
        arms['r8_expression_scalar'] = r8.strict_tail(mean, days, train, test)[0]['scalar']
    rng = np.random.default_rng(1729)
    null = []
    for _ in range(N_NULL):
        permutation = rng.permutation(len(scale))
        permuted = operator[np.ix_(permutation, permutation)]
        sign = np.sign(global_gain(x@permuted, error))
        correction = match_amplitude(x@permuted*scale, q@permuted*scale, amplitude)*sign
        null.append(baseline + correction*horizon)
    return arms, null, {'static_gain': gain, 'historical_correction_expression_rms': float(amplitude/np.sqrt(x.size))}


def orthogonal_direction(x, q, matrix):
    train = x@matrix
    energy = np.sum(x*x, axis=0)
    fitted_own_gene = np.divide(np.sum(x*train, axis=0), energy, out=np.zeros_like(energy), where=energy > 0)
    return train-x*fitted_own_gene, q@matrix-q*fitted_own_gene


def conditional_transfer(mean, days, train, test, known):
    static, x, v, q, base, scale, horizon, _ = fit_problem(mean, days, train, test, known)
    if len(days) == 4:
        rate = r8.strict_tail(mean, days, train, test)[1]['global_rate']
    else:
        rate = 0.
    standardized_correction = q*rate*horizon
    base = base + standardized_correction*scale
    residual = v - x*rate
    precision_operator = static_conditional_operator(static)
    covariance = static.T@static/len(static)
    spectral = np.linalg.solve(covariance+np.eye(len(scale)), covariance)
    np.fill_diagonal(spectral, 0.)
    arms = {'simple_reference': base, 'persistence': mean[test, -2]}
    diagnostics = {}
    for name, matrix in [('static_conditional', precision_operator), ('static_spectral', spectral)]:
        historical, incoming = orthogonal_direction(x, q, matrix)
        gain = global_gain(historical*scale, residual*scale)
        arms[name] = base + incoming*gain*scale*horizon
        training_rms = float(np.sqrt(np.mean((historical*scale)**2)))
        query_rms = float(np.sqrt(np.mean((incoming*scale)**2)))
        diagnostics[name] = {
            'fitted_gain': gain, 'historical_edges': None,
            'historical_direction_expression_rms': training_rms,
            'query_direction_expression_rms': query_rms,
            'query_to_history_direction_rms_ratio': query_rms/training_rms if training_rms else None,
        }
        if len(days) > 3:
            phases = len(days) - 2
            edge = np.tile(np.arange(phases), int(train.sum()))
            time = np.diff(days[:-1])
            edge_scores = []
            for stage in range(phases):
                keep = edge != stage
                query_edge = edge == stage
                # Fit scale and geometry on the remaining edges. Stage centering
                # uses each historical stage's observed mean.
                observed_states = x[keep]*scale
                historical_scale = np.maximum(observed_states.std(axis=0), .05)
                normalized_states = observed_states/historical_scale
                normalized_query = x[query_edge]*scale/historical_scale
                if name == 'static_conditional':
                    isolated = static_conditional_operator(normalized_states)
                else:
                    cov = normalized_states.T@normalized_states/len(normalized_states)
                    isolated = np.linalg.solve(cov+np.eye(len(scale)), cov)
                    np.fill_diagonal(isolated, 0.)
                train_direction, test_direction = orthogonal_direction(normalized_states, normalized_query, isolated)
                edge_residual = v[query_edge]*scale
                training_velocity = v[keep]*scale
                edge_rate = np.clip(global_gain(observed_states, training_velocity), -1/np.delete(time, stage).max(), 0.)
                base_error = edge_residual - x[query_edge]*scale*edge_rate
                edge_gain = global_gain(train_direction*historical_scale, training_velocity-observed_states*edge_rate)
                correction = test_direction*edge_gain*historical_scale
                edge_scores.append({'stage': int(stage), 'gain': edge_gain,
                                    'delta_mse': float(np.mean((base_error-correction)**2-base_error**2))})
            diagnostics[name]['historical_edges'] = edge_scores
    historical, _ = orthogonal_direction(x, q, precision_operator)
    amplitude = np.linalg.norm(historical*diagnostics['static_conditional']['fitted_gain']*scale)
    rng = np.random.default_rng(1729)
    null = []
    for _ in range(N_NULL):
        permutation = rng.permutation(len(scale))
        permuted = precision_operator[np.ix_(permutation, permutation)]
        train_direction, query_direction = orthogonal_direction(x, q, permuted)
        sign = np.sign(global_gain(train_direction*scale, residual*scale))
        correction = match_amplitude(train_direction*scale, query_direction*scale, amplitude)
        null.append(base+sign*correction*horizon)
    return arms, null, diagnostics


def evaluate(mean, days, units, train, test, known, predict):
    arms, permutations, detail = predict(mean, days, train, test, known)
    poisoned = mean.copy()
    if known:
        poisoned[test, -1] = 1e8
    else:
        poisoned[:, -1] = 1e8
    alternative, alternative_null, _ = predict(poisoned, days, train, test, known)
    for name, prediction in arms.items():
        np.testing.assert_array_equal(prediction, alternative[name])
    np.testing.assert_array_equal(permutations, alternative_null)
    target, group = mean[test, -1], units[test]
    scores = r8.scored(arms, target, group)
    reference = 'diagonal' if 'diagonal' in arms else 'simple_reference'
    effect = {name: {label: value-scores[reference]['component'][label]
                     for label, value in scores[name]['component'].items()} for name in scores}
    null_score = [r8.scored({'null': p}, target, group)['null'] for p in permutations]
    null_quantiles = {
        label: np.quantile([item['component'][label]-scores[reference]['component'][label]
                            for item in null_score], [.025, .5, .975]).tolist()
        for label in np.unique(group)
    }
    decomposition = {}
    residual = target-arms[reference]
    for name, prediction in arms.items():
        correction = prediction-arms[reference]
        decomposition[name] = {}
        for label in np.unique(group):
            index = group == label
            cost = float(np.mean(correction[index]**2))
            alignment = float(2*np.mean(correction[index]*residual[index]))
            observed_delta = np.mean((prediction[index]-target[index])**2-residual[index]**2)
            np.testing.assert_allclose(cost-alignment, observed_delta, atol=1e-14)
            decomposition[name][label] = {'correction_mse': cost, 'twice_alignment': alignment,
                                          'total_delta_mse': float(observed_delta)}
    return {'scores': scores, 'reference_arm': reference, 'rmse_delta_vs_reference': effect,
            'permuted_delta_rmse_component_quantiles': null_quantiles, 'diagnostics': detail,
            'mse_decomposition_vs_reference': decomposition, 'poison_max_difference': 0.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', choices=ROUNDS)
    args = parser.parse_args()
    results = []
    for study, fold, mean, unit, days, (train, test) in r8.data_folds():
        for known in ((False,) if args.round == 'F3' else (False, True)):
            evaluation = evaluate(mean, days, unit, train, test, known, ROUNDS[args.round])
            evaluation.update(study=study, fold=fold, target_phase_known=known,
                              n_train=int(train.sum()), n_test=int(test.sum()))
            results.append(evaluation)
            print(study, fold, 'known-phase' if known else 'strict tail',
                  {key: round(value['macro'], 6) for key, value in evaluation['scores'].items()})
    result = {'round': args.round, 'results': results, 'n_permutations': N_NULL,
              'source_sha256': r8.digest(Path(__file__)), 'prior_loader_sha256': r8.digest(R8),
              'input_sha256': {key: r8.digest(path) for key, path in r8.INPUTS.items()}}
    (HERE/f'{args.round}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


ROUNDS = {'F1': models, 'F2': amplitude_controls, 'F3': conditional_transfer}


if __name__ == '__main__':
    main()
