"""Audit coupled and disjoint source-moment estimates in the local Cuomo split."""

import argparse
from collections import defaultdict
import csv
from functools import partial
import importlib.util
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy


HERE = Path(__file__).resolve().parent
FOLLOWUP = HERE.parents[1] / 'r3_followup'
CANDIDATE = FOLLOWUP / 'candidate'
RESEARCH = CANDIDATE / 'LatentCellWorld_research_R3' / 'research'
CORE = CANDIDATE / 'LatentCellWorld_src_R3' / 'src'
sys.path[:0] = [str(RESEARCH), str(CORE)]
from lcw_research.baselines import ContrastKernelRidge, ContrastRidge
from lcw_research.run_archive import macro_rmse
from lcw_research.susceptibility import SharedSusceptibility

PILOT = FOLLOWUP / 'observational' / 'run.py'
spec = importlib.util.spec_from_file_location('cuomo_pilot', PILOT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

SEEDS = (71, 107, 173, 239, 307)
ALPHAS = (0.001, 0.1, 10.0)
SETTINGS = ('coupled', 'disjoint')
LOG_SCALE = np.log(2)


def load_data(project):
    base = project / 'datatset/Cuomo 2020'
    metadata = base / 'cell_metadata_cols.tsv'
    expression = base / 'log_normalised_counts.csv.zip'
    panel_path = project / 'research/phase4_r2/results/continuation/cuomo/data_receipt.json'
    historical = FOLLOWUP / 'observational' / 'evidence'
    manifest_path = historical / 'observed_summary.json'
    transform = historical / 'training_transform.npz'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    genes = json.loads(panel_path.read_text(encoding='utf-8-sig'))['measured_genes'][:256]
    if genes != manifest['expression_genes'] or len(set(genes)) != 256:
        raise ValueError('Fixed measured panel differs from the historical manifest')
    hashes = {path.relative_to(project).as_posix(): pilot.sha256(path)
              for path in (metadata, expression, panel_path)}
    if hashes != manifest['inputs_sha256'] or pilot.sha256(transform) != manifest['training_transform_sha256']:
        raise ValueError('Cuomo inputs or the historical training transform changed')
    ids, records, components = pilot.read_metadata(metadata)
    if records != manifest['records'] or components != manifest['components']:
        raise ValueError('Metadata dependency components differ from the historical split')
    print('Verified hashes and strict split. Streaming the complete expression ZIP.', flush=True)
    matrix, feature_count = pilot.read_expression(expression, ids, genes)
    with np.load(transform) as arrays:
        center = arrays['pca_center']
        pca = arrays['pca_basis']
    coordinates = (matrix - center) @ pca
    target = np.stack([matrix[row['target_cell_axis_indices']].mean(0) for row in records]) * LOG_SCALE
    latent_target = np.stack([coordinates[row['target_cell_axis_indices']].mean(0) for row in records])
    print(f'Verified {feature_count} expression rows and {len(ids)} cell identifiers.', flush=True)
    provenance = dict(input_sha256=hashes, transform_sha256=manifest['training_transform_sha256'],
                      manifest_sha256=pilot.sha256(manifest_path), expression_rows=feature_count,
                      cell_rows=len(ids), split_component_details=components)
    return matrix, coordinates, records, target, latent_target, provenance


def split_source(matrix, coordinates, records, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    means, latent_means, covariances = [], [], []
    for row in records:
        ids = rng.permutation(row['source_cell_axis_indices'])
        half = len(ids) // 2
        halves = ids[:2 * half].reshape(2, half)
        if np.intersect1d(*halves).size:
            raise ValueError('Source estimation subsets overlap')
        source_rna, source_latent = matrix[halves], coordinates[halves]
        means.append(source_rna.mean(1) * LOG_SCALE)
        latent_means.append(source_latent.mean(1))
        covariances.append([np.cov(cells, bias=True, rowvar=False) for cells in source_latent])
    return tuple(np.stack(block, axis=1) for block in (means, latent_means, covariances))


def outcome_predictions(source, latent, cov, target, latent_target, units, train, validation, test):
    # Pairing preserves source offsets and training deltas within this orientation.
    delta = target - source
    latent_delta = latent_target - latent
    actions = np.ones((len(source), 1))
    used = np.r_[validation, test]
    validation_target = target[validation]
    score = partial(macro_rmse, true=validation_target, unit_ids=units[validation])
    train_units = units[train].tolist()
    readout_grid = [ContrastRidge(alpha).fit(latent_delta[train], delta[train]) for alpha in ALPHAS]
    base = source[used]
    historical_index = min(range(len(ALPHAS)), key=lambda i: score(
        source[validation] + readout_grid[i].predict(latent_delta[validation])))
    tri = np.triu_indices(latent.shape[1])
    diagonal = np.arange(latent.shape[1])
    latent_trials, baseline_trials = {}, {}

    for setting, current in zip(SETTINGS, cov, strict=True):
        diag_cov = np.zeros_like(current)
        diag_cov[:, diagonal, diagonal] = current[:, diagonal, diagonal]
        pooled = np.broadcast_to(current[train].mean(0), current.shape)
        covariance_arms = {'full': current, 'zero_refit': current, 'diagonal': diag_cov, 'pooled': pooled}
        latent_trials[setting] = {}
        for arm, current_cov in covariance_arms.items():
            options = []
            for alpha in ALPHAS:
                model = SharedSusceptibility(alpha=alpha, coordinate_id='cuomo_training_day2_pca8',
                                             action_schema_id='cuomo_categorical_protocol_stage_v1')
                model.fit(current_cov[train], actions[train], latent_delta[train], training_units=train_units,
                          mode='zero' if arm == 'zero_refit' else 'refit')
                norm = np.linalg.norm(model.self_operator_)
                options.append((model.predict(current_cov[used], actions[used]), float(norm)))
            latent_trials[setting][arm] = options
        moment_state = np.column_stack((latent, current[:, tri[0], tri[1]]))
        baseline_trials[setting] = {}
        for arm, state in (('moment_krr', moment_state), ('rna_krr', source)):
            baseline_trials[setting][arm] = [base + ContrastKernelRidge(alpha).fit(
                state[train], actions[train], delta[train]).predict(state[used], actions[used]) for alpha in ALPHAS]

    n_val = len(validation)
    scored = []
    for readout in readout_grid:
        by_setting = {}
        for setting, trials in latent_trials.items():
            by_setting[setting] = {}
            for arm, options in trials.items():
                candidates = []
                for alpha, (response, norm) in zip(ALPHAS, options, strict=True):
                    estimate = base + readout.predict(response)
                    candidates.append((score(estimate[:n_val]), alpha, norm, estimate[n_val:]))
                by_setting[setting][arm] = min(candidates, key=lambda option: (option[0], option[1]))
        scored.append(by_setting)
    full_chain_index = min(range(len(ALPHAS)), key=lambda i: np.mean([
        scored[i][setting]['full'][0] for setting in SETTINGS]))
    predictions, selections = {}, {}
    for readout_name, index in (('full_chain', full_chain_index), ('true_delta_validation', historical_index)):
        predictions[readout_name] = {}
        selections[readout_name] = dict(readout_alpha=ALPHAS[index], settings={})
        for setting in SETTINGS:
            choices = dict(scored[index][setting])
            for arm, options in baseline_trials[setting].items():
                choices[arm] = min(((score(p[:n_val]), alpha, None, p[n_val:])
                                    for alpha, p in zip(ALPHAS, options, strict=True)),
                                   key=lambda option: (option[0], option[1]))
            selections[readout_name]['settings'][setting] = {
                arm: dict(alpha=alpha, validation_rmse=error, operator_norm=norm)
                for arm, (error, alpha, norm, _) in choices.items()}
            predictions[readout_name][setting] = {arm: result[-1] for arm, result in choices.items()}
            predictions[readout_name][setting].update(
                persistence=source[test], training_mean_shift=source[test] + delta[train].mean(0))
    return predictions, selections


def aggregate(rows):
    groups = defaultdict(list)
    by_repeat = defaultdict(list)
    for row in rows:
        key = row['readout'], row['setting'], row['unit_id'], row['arm']
        groups[key].append(row['rmse'])
        by_repeat[key[:2] + (row['seed'], row['orientation']) + key[2:]].append(row['rmse'])
    scores = {group: float(np.mean(values)) for group, values in groups.items()}
    repeated = {group: float(np.mean(values)) for group, values in by_repeat.items()}
    result = {}
    for readout in sorted({group[0] for group in groups}):
        units = sorted({group[2] for group in groups})
        arms = sorted({group[3] for group in groups})
        result[readout] = {'settings': {}, 'effect_change': {}}
        comparison_arms = ('zero_refit', 'moment_krr', 'rna_krr', 'diagonal', 'pooled')
        for setting in SETTINGS:
            component = {unit: {arm: scores[readout, setting, unit, arm] for arm in arms} for unit in units}
            macro = {arm: float(np.mean([component[unit][arm] for unit in units])) for arm in arms}
            comparisons = {}
            for rival in comparison_arms:
                by_unit = {unit: component[unit][rival] - component[unit]['full'] for unit in units}
                by_partition = [float(np.mean([repeated[readout, setting, seed, orientation, unit, rival]
                                               - repeated[readout, setting, seed, orientation, unit, 'full']
                                               for unit in units]))
                                for seed in SEEDS for orientation in ('A', 'B')]
                comparisons[rival] = dict(full_rmse_improvement=macro[rival] - macro['full'],
                                          improvement_pct=100 * (1 - macro['full'] / macro[rival]),
                                          wins=sum(value > 0 for value in by_unit.values()), unit_effects=by_unit,
                                          partition_effect_range=[min(by_partition), max(by_partition)],
                                          partition_wins=sum(value > 0 for value in by_partition))
            result[readout]['settings'][setting] = dict(component_rmse=component, macro_rmse=macro,
                                                        full_vs=comparisons)
        conditions = result[readout]['settings']
        for rival in comparison_arms:
            disjoint = conditions['disjoint']['full_vs'][rival]
            coupled = conditions['coupled']['full_vs'][rival]
            result[readout]['effect_change'][rival] = dict(
                disjoint_minus_coupled=disjoint['full_rmse_improvement'] - coupled['full_rmse_improvement'],
                unit_effects={unit: disjoint['unit_effects'][unit] - coupled['unit_effects'][unit] for unit in units})
    return result


def run(project, out):
    matrix, coordinates, records, target, latent_target, provenance = load_data(project)
    units = np.asarray([row['unit_id'] for row in records])
    splits = np.asarray([row['split'] for row in records])
    train, validation, test = (np.flatnonzero(splits == name) for name in ('train', 'validation', 'test'))
    changed = target.copy()
    changed_latent = latent_target.copy()
    changed[test] = -1e6
    changed_latent[test] = 1e6
    rows, selections = [], []
    for seed in SEEDS:
        sources, means, covariances = split_source(matrix, coordinates, records, seed)
        for i, orientation in enumerate(('A', 'B')):
            cov = covariances[[i, 1 - i]]
            estimate = partial(outcome_predictions, sources[i], means[i], cov,
                               units=units, train=train, validation=validation, test=test)
            predictions, selection = estimate(target, latent_target)
            checked_predictions, checked_selection = estimate(changed, changed_latent)
            if selection != checked_selection:
                raise RuntimeError('Test labels changed model selection')
            selections.append(dict(seed=seed, orientation=orientation, readouts=selection))
            for readout, settings in predictions.items():
                for setting, arms in settings.items():
                    for arm, pred in arms.items():
                        if not np.array_equal(pred, checked_predictions[readout][setting][arm]):
                            raise RuntimeError('Test labels changed predictions')
                        error = np.sqrt(np.mean((pred - target[test]) ** 2, axis=1))
                        for index, rmse in zip(test, error, strict=True):
                            rows.append(dict(seed=seed, orientation=orientation, readout=readout, setting=setting,
                                             arm=arm, record_index=int(index), unit_id=records[index]['unit_id'],
                                             source_cells_per_moment=records[index]['source_cells'] // 2,
                                             rmse=float(rmse)))
        print(f'Scored both orientations for seed {seed}.', flush=True)
    result = aggregate(rows)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'unit_scores.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = np.array([row['source_cells'] // 2 for row in records])
    provenance.update(split_population_counts=dict(train=len(train), validation=len(validation), test=len(test)),
                      source_cells_per_moment_by_split={name: [int(counts[splits == name].min()),
                                                               int(counts[splits == name].max())]
                                                        for name in ('train', 'validation', 'test')})
    pilot.write_json(out / 'result.json', dict(
        status='completed_strict_observational_sampling_audit', provenance=provenance,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        score_units='natural-log expression', seeds=SEEDS, alphas=ALPHAS, test_label_invariance=True,
        results=result, selections=selections, unit_scores_sha256=pilot.sha256(out / 'unit_scores.csv'),
        source_sha256={path.name: pilot.sha256(path) for path in (Path(__file__), HERE / 'protocol.md',
            RESEARCH / 'lcw_research' / 'susceptibility.py', RESEARCH / 'lcw_research' / 'baselines.py',
            RESEARCH / 'lcw_research' / 'run_archive.py')}, pilot_source_sha256=pilot.sha256(PILOT)))
    print(json.dumps(result['full_chain'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    run(args.project.resolve(), args.out.resolve())
