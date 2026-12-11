"""Run the frozen Cuomo observational population forecasting protocol."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import cdist


SEED = 71
WIDTH = 8
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_metadata(path):
    roles = ('donor', 'experiment', 'day', 'plate_id', 'sample_id', 'cell_name')
    groups, plates, links = defaultdict(list), defaultdict(set), defaultdict(set)
    ids = []
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file, delimiter='\t')
        header = next(reader)
        positions = [1 + header.index(name) for name in roles]
        for index, row in enumerate(reader):
            donor, exp, day, plate, sample, cell = (row[pos] for pos in positions)
            if row[0] != cell or any(value in ('', 'NA') for value in (donor, exp, day, plate, sample, cell)):
                raise ValueError('Metadata identity missing or misaligned')
            ids.append(cell)
            key = donor, exp, day
            groups[key].append(index)
            plates[key].add(plate)
            node = ('donor', donor)
            for item in (('experiment', exp), ('plate', plate), ('sample', sample)):
                links[node].add(item)
                links[item].add(node)
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate cell IDs')
    components, membership = {}, {}
    for start in sorted(links):
        if start in membership:
            continue
        current, pending = set(), [start]
        while pending:
            vertex = pending.pop()
            if vertex not in current:
                current.add(vertex)
                pending.extend(links[vertex] - current)
        component_id = 'Cuomo/' + min(value for kind, value in current if kind == 'experiment')
        membership.update(dict.fromkeys(current, component_id))
        components[component_id] = dict(Counter(kind for kind, _ in current))
    pairs = []
    for first in sorted(groups):
        donor, exp, day = first
        second = donor, exp, 'day3'
        if day != 'day2' or min(len(groups[first]), len(groups.get(second, ()))) < 10:
            continue
        pairs.append((first, second, membership['donor', donor]))
    counts = Counter(component for _, _, component in pairs)
    training, *remaining = sorted(counts, key=lambda component: (-counts[component], component))
    validation, *testing = sorted(remaining)
    split = {training: 'train', validation: 'validation', **dict.fromkeys(testing, 'test')}
    records = []
    for first, second, unit_id in pairs:
        source_id = 'Cuomo/' + '/'.join(first)
        target_id = 'Cuomo/' + '/'.join(second)
        donor, exp, _ = first
        records.append(dict(unit_id=unit_id, donor_id=donor, experiment_id=exp,
                            source_sample_id=source_id, target_sample_id=target_id, control_id=source_id,
                            action_id='day2_to_day3_observation', split=split[unit_id],
                            source_plate_ids=sorted(plates[first]), target_plate_ids=sorted(plates[second]),
                            source_cells=len(groups[first]), target_cells=len(groups[second]),
                            source_cell_axis_indices=groups[first], target_cell_axis_indices=groups[second]))
    for field in ('donor_id', 'experiment_id', 'source_plate_ids', 'target_plate_ids'):
        by_role = defaultdict(set)
        for record in records:
            value = record[field]
            by_role[record['split']].update(value if isinstance(value, list) else [value])
        if sum(map(len, by_role.values())) != len(set.union(*by_role.values())):
            raise ValueError(f'Split isolation failed for {field}')
    for component, summary in components.items():
        summary.update(eligible_pairs=counts[component], split=split.get(component))
    return ids, records, components


def read_expression(path, ids, genes):
    matrix = np.zeros((len(ids), len(genes)), dtype=np.float64)
    wanted = {gene: index for index, gene in enumerate(genes)}
    seen = set()
    with ZipFile(path) as zip_file:
        with zip_file.open('log_normalised_counts.csv') as stream:
            header = next(csv.reader([stream.readline().decode('utf-8')]))
            if header[1:] != ids:
                raise ValueError('Expression and metadata axes differ')
            for line in stream:
                label, values = line.split(b',', 1)
                gene = label.decode('utf-8').strip('"').split('_', 1)[0]
                if gene in seen:
                    raise ValueError(f'Duplicate published gene ID {gene}')
                seen.add(gene)
                if gene in wanted:
                    values = np.fromstring(values.decode('ascii'), dtype=np.float64, sep=',')
                    if len(values) != len(ids) or not np.isfinite(values).all() or np.any(values < 0):
                        raise ValueError(f'Invalid selected expression for {gene}')
                    matrix[:, wanted[gene]] = values
    if wanted.keys() - seen or len(seen) != 11231:
        raise ValueError('Published feature axis incomplete')
    return matrix, len(seen)


def fit_basis(matrix, records, train):
    training_indices = np.concatenate([records[i]['source_cell_axis_indices'] for i in train])
    training_cells = matrix[training_indices]
    center = training_cells.mean(0)
    centered = training_cells - center
    _, axes = np.linalg.eigh(centered.T @ centered)
    pca = axes[:, -WIDTH:][:, ::-1]
    signs = np.sign(pca[np.abs(pca).argmax(0), np.arange(WIDTH)])
    pca = pca * signs
    random, _ = np.linalg.qr(np.random.default_rng(SEED).standard_normal(pca.shape))
    return center, pca, random


def population_features(matrix, records, center, pca, random):
    triangle = np.triu_indices(WIDTH)
    sources, targets, source_z, target_z, pca_cov, random_cov = [], [], [], [], [], []
    for record in records:
        source = matrix[record['source_cell_axis_indices']]
        target = matrix[record['target_cell_axis_indices']]
        sources.append(source.mean(0))
        targets.append(target.mean(0))
        zp = (source - center) @ pca
        zr = (source - center) @ random
        source_z.append(zp.mean(0))
        target_z.append(((target - center) @ pca).mean(0))
        pca_cov.append(np.cov(zp, bias=True, rowvar=False))
        random_cov.append(np.cov(zr, bias=True, rowvar=False)[triangle])
    full_covariance = np.stack(pca_cov)
    return (np.stack(sources), np.stack(targets), np.stack(source_z), np.stack(target_z),
            full_covariance, full_covariance[:, triangle[0], triangle[1]], np.stack(random_cov))


def normalize(block, train):
    center = block[train].mean(0)
    scale = block[train].std(0)
    normalized = np.divide(block - center, scale, out=np.zeros_like(block), where=scale > 1e-12)
    return normalized / np.sqrt(block.shape[1]), center, scale


def fit_models(arms, source, labels, train, val, test):
    change = labels[train] - source[train]
    mean = change.mean(0)
    targets = change - mean
    predictions = dict(persistence=source[test], training_mean_shift=source[test] + mean)
    selected = {}
    for arm, features in arms.items():
        distance = cdist(features, features[train], 'sqeuclidean')
        training_distance = distance[train]
        bandwidth = np.median(training_distance[training_distance > 0])
        kernels = {'ridge': [(None, features @ features[train].T)],
                   'krr': [(factor, np.exp(-distance / (bandwidth * factor))) for factor in (0.5, 1.0, 2.0)]}
        for family, family_kernels in kernels.items():
            best = float('inf')
            for factor, kernel in family_kernels:
                for alpha in ALPHAS:
                    weights = np.linalg.solve(kernel[train] + alpha * np.eye(len(train)), targets)
                    estimate = source[val] + mean + kernel[val] @ weights
                    error = np.sqrt(np.mean((estimate - labels[val])**2, axis=1)).mean()
                    if error < best:
                        name = f'{family}_{arm}'
                        best = error
                        selected[name] = dict(alpha=alpha, bandwidth_factor=factor, validation_rmse=float(error))
                        predictions[name] = source[test] + mean + kernel[test] @ weights
    return predictions, selected


def run(project, out):
    base = project / 'datatset/Cuomo 2020'
    metadata = base / 'cell_metadata_cols.tsv'
    expression = base / 'log_normalised_counts.csv.zip'
    panel_path = project / 'research/phase4_r2/results/continuation/cuomo/data_receipt.json'
    panel = json.loads(panel_path.read_text(encoding='utf-8-sig'))
    genes = panel['measured_genes'][:256]
    if len(set(genes)) != 256:
        raise ValueError('The fixed measured panel must contain 256 unique genes')
    inputs = {path.relative_to(project).as_posix(): sha256(path) for path in (metadata, expression, panel_path)}
    if any(inputs.get(path) != expected for path, expected in panel['input_sha256'].items()):
        raise ValueError('The actual input hashes differ from the R2 panel receipt')
    ids, records, components = read_metadata(metadata)
    def indices(split):
        return np.asarray([i for i, row in enumerate(records) if row['split'] == split])
    train, val, test = (indices(split) for split in ('train', 'validation', 'test'))
    print('Population pairs train/validation/test', len(train), len(val), len(test), flush=True)
    matrix, feature_count = read_expression(expression, ids, genes)
    print('Verified published expression rows', feature_count, flush=True)
    center, pca, random = fit_basis(matrix, records, train)
    source, target, src_z, tgt_z, full_cov, pca_cov, rnd_cov = population_features(matrix, records, center, pca, random)
    rna, rna_center, rna_scale = normalize(source, train)
    pca_cov, cov_center, cov_scale = normalize(pca_cov, train)
    rnd_cov, rnd_center, rnd_scale = normalize(rnd_cov, train)
    arms = {'rna': rna, 'rna_pca_cov': np.column_stack((rna, pca_cov)),
            'rna_random_cov': np.column_stack((rna, rnd_cov))}
    predictions, selected = fit_models(arms, source, target, train, val, test)
    corrupted = target.copy()
    corrupted[test] = -1e6
    check_predictions, check_selected = fit_models(arms, source, corrupted, train, val, test)
    if selected != check_selected or not all(np.array_equal(value, check_predictions[arm]) for arm, value in predictions.items()):
        raise RuntimeError('Test labels changed selections or predictions')
    component_scores = defaultdict(dict)
    rows = []
    unit_ids = np.asarray([row['unit_id'] for row in records])[test]
    for arm, estimate in predictions.items():
        errors = np.sqrt(np.mean((estimate - target[test])**2, axis=1))
        for i, error in zip(test, errors):
            rows.append(dict(arm=arm, record_index=int(i), unit_id=records[i]['unit_id'], rmse=float(error)))
        for unit in sorted(set(unit_ids)):
            component_scores[unit][arm] = float(errors[unit_ids == unit].mean())
    macro = {arm: float(np.mean([scores[arm] for scores in component_scores.values()])) for arm in predictions}
    comparisons = []
    for family in ('ridge', 'krr'):
        for rival in (f'{family}_rna', f'{family}_rna_random_cov'):
            candidate = f'{family}_rna_pca_cov'
            per_unit = {unit: dict(improvement=scores[rival] - scores[candidate],
                                   improvement_pct=100 * (1 - scores[candidate] / scores[rival]))
                        for unit, scores in component_scores.items()}
            improvements = [effect['improvement'] for effect in per_unit.values()]
            comparisons.append(dict(candidate=candidate, reference=rival, unit_effects=per_unit,
                                    macro_improvement=macro[rival] - macro[candidate],
                                    macro_improvement_pct=100 * (1 - macro[candidate] / macro[rival]),
                                    component_range=[min(improvements), max(improvements)],
                                    wins=sum(improvement > 0 for improvement in improvements)))
    out.mkdir(parents=True, exist_ok=False)
    transform = out / 'training_transform.npz'
    np.savez_compressed(transform, pca_center=center, pca_basis=pca, random_basis=random,
                        rna_center=rna_center, rna_scale=rna_scale, pca_cov_center=cov_center,
                        pca_cov_scale=cov_scale, random_cov_center=rnd_center, random_cov_scale=rnd_scale)
    mask = out / 'feature_mask.json'
    write_json(mask, dict(expression_genes=genes, measured=[True] * len(genes)))
    summary = out / 'observed_summary.npz'
    # The R2 receipt records log2(1+x) for Cuomo. Convert the archive RNA arrays
    # to the R3 natural-log contract while preserving published units for scoring.
    np.savez_compressed(summary, source_mean=src_z, target_mean=tgt_z, source_covariance=full_cov,
                        action=np.ones((len(records), 1)), reference_action=np.zeros((len(records), 1)),
                        source_rna_mean=source * np.log(2), target_rna_mean=target * np.log(2))
    write_json(out / 'observed_summary.json', dict(
        schema='lcw.unpaired.summary.v1', reference_semantics='observational_stage',
        coordinate_id='cuomo_training_day2_pca8', coordinate_features=[f'PC{i}' for i in range(1, 9)],
        action_schema_id='cuomo_categorical_protocol_stage_v1',
        training_transform_sha256=sha256(transform), feature_mask_sha256=sha256(mask),
        program_or_feature_provenance='Nonbiological PCA fitted only on eligible training Day 2 cells. PCA input uses Cuomo published log2(1+x).',
        expression_genes=genes, npz_sha256=sha256(summary),
        indivisible_relations=['unit_id', ['source_sample_id', 'target_sample_id', 'control_id'], 'donor_id', 'experiment_id'],
        records=records, components=components, inputs_sha256=inputs,
        rna_expression='Natural log units converted from published Cuomo log2(1+x) for the R3 archive only.',
        reference_detail='Day 2 is a protocol stage reference. Contrast 1 denotes observed Day 2 to Day 3.' ))
    with (out / 'unit_rows.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / 'predictions.npz', test_indices=test, target=target[test], **predictions)
    result = dict(status='completed_exploratory_observational_pilot', input_sha256=inputs,
                  software=dict(python=platform.python_version(), numpy=np.__version__),
                  observed_expression_rows=feature_count, observed_cell_rows=len(ids),
                  component_counts={name: len({records[i]['unit_id'] for i in subset})
                                    for name, subset in [('train', train), ('validation', val), ('test', test)]},
                  split_component_details=components, test_label_invariance=True,
                  selection=selected, component_rmse=component_scores, macro_rmse=macro,
                  comparisons=comparisons, seed=SEED, evidence_sha256={
                      path.name: sha256(path) for path in sorted(out.iterdir())})
    result['producer_sha256'] = sha256(Path(__file__))
    result['protocol_sha256'] = sha256(Path(__file__).with_name('protocol.md'))
    write_json(out / 'result.json', result)
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    run(args.project.resolve(), args.out.resolve())
