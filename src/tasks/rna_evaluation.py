"""Population endpoint evaluation; no inferred pairing of source/target cells.

All simple baselines fit the original training split. One-way cluster bootstrap
units follow the holdout protocol; crossed dependencies remain explicit limits.
"""
import hashlib
import numpy as np
import torch
from src.world.blocks import masked_mean

METRICS = ('energy', 'mean_rmse', 'delta_rmse', 'delta_correlation', 'variance_rmse')


def energy(x, y):
    """Finite empirical energy-distance V statistic, not an unbiased score."""
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(len(x), len(y), x.shape[1]) < 1:
        raise ValueError('energy needs nonempty [samples, shared_features]')
    x, y = x.float(), y.float()
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('nonfinite energy inputs')
    return (2 * torch.cdist(x, y).mean() - torch.cdist(x, x).mean() - torch.cdist(y, y).mean()) / x.shape[1] ** .5


def _correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    denominator = x.norm() * y.norm()
    return None if denominator < 1e-8 else float((x @ y / denominator).clamp(-1, 1))


def _measured_cloud(cloud, i):
    valid = cloud['valid'][i]
    if not valid.any():
        raise ValueError('empty evaluation population')
    return cloud['x'][i, valid], cloud['observed'][i, valid].all(0)


def distribution_metrics(pred, target, source, program_matrix=None):
    """Compare independent populations on their fully measured common panel.

    Delta RMSE equals mean RMSE because both effects subtract the same source.
    Delta correlation and variance error provide different information.
    """
    out = {key: [] for key in METRICS}
    if program_matrix is not None:
        out.update(program_delta_rmse=[], program_delta_correlation=[], program_coverage_mean=[])
    for i in range(pred.shape[0]):
        yy, target_panel = _measured_cloud(target, i)
        ss, source_panel = _measured_cloud(source, i)
        panel = target_panel & source_panel
        if not panel.any():
            raise ValueError('no common fully measured source/target panel')
        x, y, s = pred[i][:, panel], yy[:, panel], ss[:, panel]
        dx, dy = x.mean(0) - s.mean(0), y.mean(0) - s.mean(0)
        mean_rmse = float((x.mean(0) - y.mean(0)).square().mean().sqrt())
        out['energy'].append(float(energy(x, y)))
        out['mean_rmse'].append(mean_rmse)
        out['delta_rmse'].append(mean_rmse)
        out['delta_correlation'].append(_correlation(dx, dy))
        out['variance_rmse'].append(float((x.var(0, unbiased=False) - y.var(0, unbiased=False)).square().mean().sqrt()))
        if program_matrix is not None:
            matrix = torch.as_tensor(program_matrix, device=x.device, dtype=x.dtype)
            if matrix.ndim != 2 or matrix.shape[0] != pred.shape[-1]:
                raise ValueError('program_matrix [genes, programs]')
            available = matrix[panel].abs().sum(0)
            selected = available > 0
            if selected.any():
                weights = matrix[panel][:, selected] / available[selected]
                px, py = dx @ weights, dy @ weights
                out['program_delta_rmse'].append(float((px - py).square().mean().sqrt()))
                out['program_delta_correlation'].append(_correlation(px, py))
                out['program_coverage_mean'].append(float((available / matrix.abs().sum(0).clamp_min(1e-12)).mean()))
            else:
                for name in ('program_delta_rmse', 'program_delta_correlation', 'program_coverage_mean'):
                    out[name].append(None)
    return out


def baseline_features(batch, action=True, source=True):
    src, condition = batch['source'], batch['condition']
    parts = []
    if source:
        parts = [masked_mean(src['x'], src['valid']), src['observed'].any(1).float()]
        if 'context' in src:
            parts += [src['context'].masked_fill(~src['context_mask'], 0), src['context_mask'].float()]
    if action:
        for key in sorted(condition['features']):
            mask = condition['masks'][key] & condition['active'][:, None]
            parts += [condition['features'][key].masked_fill(~mask, 0), mask.float()]
        dose = condition['intensity'].masked_fill(~condition['active'], 0)
        parts += [dose.log1p()[:, None], condition['active'].float()[:, None]]
    if not parts:
        raise ValueError('baseline requires source or action features')
    return torch.cat(parts, 1)


def _baseline_mode(batch, mode):
    if mode not in ('full', 'source_only', 'action_only'):
        raise ValueError('ridge mode')
    return baseline_features(batch, action=mode != 'source_only', source=mode != 'action_only')


@torch.no_grad()
def fit_ridge(a, stats, device, batch_size, cap, seed, alpha=1., mode='full'):
    """Fit population effect ridge on original train rows only.

    Default return stays the legacy (mean, scale, coefficient) tuple. Optional
    modes return a dict carrying their feature schema; no held-out targets fit.
    """
    if alpha <= 0:
        raise ValueError('positive ridge alpha required')
    rng = np.random.default_rng(seed)
    xx, yy, panels = [], [], []
    train = a.indices('train')
    if not len(train):
        raise ValueError('ridge needs reference training populations')
    for start in range(0, len(train), batch_size):
        batch = a.batch(train[start:start + batch_size], stats, device, cap, rng)
        xx.append(_baseline_mode(batch, mode).cpu().double())
        yy.append((masked_mean(batch['target']['x'], batch['target']['valid']) - masked_mean(batch['source']['x'], batch['source']['valid'])).cpu().double())
        panels.append(batch['target']['observed'].any(1).cpu())
    x, y, panel = torch.cat(xx), torch.cat(yy), torch.cat(panels)
    mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
    x = (x - mean) / scale
    x = torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype)), 1)
    coefficient = torch.zeros(x.shape[1], y.shape[1], dtype=x.dtype)
    patterns, inverse = torch.unique(panel.T, dim=0, return_inverse=True)
    for j, selected in enumerate(patterns):
        columns = torch.where(inverse == j)[0]
        xx, yy = x[selected], y[selected][:, columns]
        if not len(xx):
            continue
        if len(xx) < xx.shape[1]:
            coefficient[:, columns] = xx.T @ torch.linalg.solve(xx @ xx.T + alpha * torch.eye(len(xx), dtype=x.dtype), yy)
        else:
            coefficient[:, columns] = torch.linalg.solve(xx.T @ xx + alpha * torch.eye(xx.shape[1], dtype=x.dtype), xx.T @ yy)
    params = (mean, scale, coefficient)
    return params if mode == 'full' else {'mode': mode, 'params': params}


def ridge_predict(batch, params):
    mode = params['mode'] if isinstance(params, dict) else 'full'
    mean, scale, coefficient = params['params'] if isinstance(params, dict) else params
    x = (_baseline_mode(batch, mode).cpu().double() - mean) / scale
    x = torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype)), 1)
    return (x @ coefficient).to(batch['source']['x'])


@torch.no_grad()
def fit_mean_effect(a, stats, device, cap, seed):
    total, count = torch.zeros(a.genes, dtype=torch.float64), torch.zeros(a.genes, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    for row in a.indices('train'):
        batch = a.batch([row], stats, device, cap, rng)
        panel = batch['target']['observed'].any(1)[0].cpu()
        delta = (masked_mean(batch['target']['x'], batch['target']['valid']) - masked_mean(batch['source']['x'], batch['source']['valid']))[0].cpu().double()
        total += delta.masked_fill(~panel, 0)
        count += panel
    return total / count.clamp_min(1)


def summarize(records, key, cluster='group'):
    scores = []
    for name in sorted({str(r[cluster]) for r in records}):
        values = [r.get(key) for r in records if str(r[cluster]) == name and r.get(key) is not None]
        if values:
            scores.append(float(np.mean(values)))
    return None if not scores else float(np.mean(scores))


def bootstrap(records, base, seed=7, n=500, cluster='group', metric='energy'):
    differences = []
    for name in sorted({str(r[cluster]) for r in records}):
        values = [r['model_' + metric] - r[base + '_' + metric] for r in records
                  if str(r[cluster]) == name and r.get('model_' + metric) is not None and r.get(base + '_' + metric) is not None]
        if values:
            differences.append(np.mean(values))
    if len(differences) < 2:
        return None
    ds = np.asarray(differences)
    rng = np.random.default_rng(seed)
    samples = np.mean(rng.choice(ds, (n, len(ds)), replace=True), 1)
    return {'mean': float(ds.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
            'groups': len(ds), 'clusters': len(ds), 'cluster_unit': cluster,
            'metric': metric, 'direction': 'model_minus_comparator; negative favors model for errors'}


def cluster_for_protocol(protocol):
    return {'cold_condition': 'condition', 'cold_family': 'family', 'cold_context': 'background',
            'group': 'group', 'joint': 'joint_component'}[protocol]


def _joint_components(records):
    """Conservatively connect records sharing any held-out dependency axis."""
    parents = list(range(len(records)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, record in enumerate(records):
        for key in ('group', 'condition', 'family', 'background'):
            value = (key, record[key])
            if value in seen:
                parents[find(i)] = find(seen[value])
            else:
                seen[value] = i
    for i, record in enumerate(records):
        record['joint_component'] = str(find(i))


def _panel(a, row):
    observed = a.data['source_observed'][row]
    return observed if observed.ndim == 1 else observed[a.data['source_valid'][row]][0]


def _descriptor_signature(a, row):
    h = hashlib.sha256()
    for key in sorted(a.action_blocks):
        mask = a.data['action_' + key + '_mask'][row]
        value = a.data['action_' + key + '_x'][row]
        h.update(mask.tobytes())
        h.update(np.asarray(np.where(mask, value, 0), np.float32).tobytes())
    return h.hexdigest()


def _descriptors_differ(a, i, j):
    different = False
    for key in sorted(a.action_blocks):
        mi, mj = a.data['action_' + key + '_mask'][i], a.data['action_' + key + '_mask'][j]
        # Avoid a diagnostic that merely exploits different missingness patterns.
        if not np.array_equal(mi, mj):
            return False
        xi, xj = a.data['action_' + key + '_x'][i], a.data['action_' + key + '_x'][j]
        different |= not np.allclose(xi[mi], xj[mj], rtol=1e-6, atol=1e-7)
    return different


def diagnostic_candidates(a, row, selected):
    """Compatible metadata-only alternatives; never inspect target outcomes."""
    same = [int(j) for j in selected if j != row and a.data['background_id'][j] == a.data['background_id'][row]
            and np.array_equal(_panel(a, row), _panel(a, j))]
    actions = [j for j in same if a.data['active'][row] and a.data['active'][j] and _descriptors_differ(a, row, j)]
    # Match dose if available; otherwise explicitly shuffle the complete action.
    equal_dose = [j for j in actions if np.isclose(a.data['intensity'][j], a.data['intensity'][row])]
    sources = [j for j in same if a.sources[j] != a.sources[row]]
    return (equal_dose or actions), sources


def _physical_sets(registry):
    out = {'sample_id': set(), 'donor_id': set(), 'section_id': set()}
    for key, values in registry.items():
        for field in out:
            if key.endswith(field):
                out[field].update(values)
    return out


def audit_external(p, a, reference, split):
    """Use original reference data only for identity checks and train baselines."""
    from src.world.training import _physical_registry
    selected = a.indices(split)
    seen = np.flatnonzero(reference.splits != 'test')
    groups = set(p.get('train_groups', [])) | set(p.get('val_groups', [])) | set(p.get('pretrain_used_groups', [])) | set(reference.groups[seen])
    populations = set(p.get('endpoint_used_populations', [])) | set(p.get('pretrain_used_populations', [])) | set(reference.sources[seen]) | set(reference.target_ids[seen])
    if groups & set(a.groups[selected]):
        raise ValueError('external evaluation overlaps fitted/selected biological groups')
    if populations & (set(a.sources[selected]) | set(a.target_ids[selected])):
        raise ValueError('external evaluation overlaps fitted/selected source or target populations')
    old_registry = _physical_sets(p.get('physical_identity_registry', {}))
    for extra in (p.get('pretrain_physical_identity_registry', {}), _physical_registry(reference, seen)):
        for key, values in _physical_sets(extra).items():
            old_registry[key].update(values)
    new_registry = _physical_sets(_physical_registry(a, selected))
    for field in old_registry:
        if old_registry[field] & new_registry[field]:
            raise ValueError('external evaluation overlaps physical ' + field)
    active = selected[a.data['active'][selected]]
    old_active = seen[reference.data['active'][seen]]
    fields = {'cold_condition': ('condition_id',), 'cold_family': ('condition_id', 'family_id'),
              'cold_context': ('background_id',), 'joint': ('condition_id', 'family_id', 'background_id'), 'group': ()}[a.protocol]
    for field in fields:
        if set(a.data[field][active]) & set(reference.data[field][old_active]):
            raise ValueError('external holdout protocol overlaps fitted ' + field)
    if a.protocol in ('cold_condition', 'cold_family', 'joint'):
        if {_descriptor_signature(a, i) for i in active} & {_descriptor_signature(reference, i) for i in old_active}:
            raise ValueError('external held-out descriptor aliases overlap fitted actions')
    return {'group_and_population_audit': 'passed',
            'physical_identity_audit': 'checked_declared_ids' if any(new_registry.values()) else 'metadata_unavailable',
            'physical_identity_limit': 'cannot detect undisclosed or renamed physical identities'}


def _summary(records, keys, cluster):
    return {key: summarize(records, key, cluster) for key in keys}


@torch.no_grad()
def evaluate(checkpoint, data, device='cpu', seed=7, cap=64, draws=64, steps=12, split='test', reference_data=None):
    from src.world.training import load_experiment, file_hash
    from src.world.data import Archive
    from src.world.encoder import validate_query_schema
    from src.runtime import setup
    if split not in ('val', 'test') or min(cap, draws, steps) < 1:
        raise ValueError('held-out split and positive evaluation budgets required')
    device = setup(seed, device)
    model, p, stats = load_experiment(checkpoint, device)
    archive = Archive(data, 'endpoint')
    validate_query_schema(archive.schema(), p['schema'])
    external = file_hash(data) != p['archive_hash']
    if external and reference_data is None:
        raise ValueError('external evaluation requires --reference-data pointing to the original fit archive')
    reference = Archive(reference_data, 'endpoint') if reference_data is not None else archive
    if file_hash(reference_data if reference_data is not None else data) != p['archive_hash']:
        raise ValueError('reference-data must be the exact original fit archive with matching schema')
    if reference is not archive:
        validate_query_schema(reference.schema(), p['schema'])
    audit = audit_external(p, archive, reference, split) if external else {'group_and_population_audit': 'original_archive_split_contract'}
    model.eval()
    ridges = {name: fit_ridge(reference, stats, device, 8, cap, seed, mode=mode)
              for name, mode in [('ridge', 'full'), ('source_only_ridge', 'source_only'), ('action_only_ridge', 'action_only')]}
    mean_effect = fit_mean_effect(reference, stats, device, cap, seed)
    selected = archive.indices(split)
    rng = np.random.default_rng(seed)
    records = []
    matrix = model.world.encoder.program_matrix
    metric_keys = []
    diagnostic_totals = {'action_shuffle_eligible_rows': 0, 'source_swap_eligible_rows': 0}
    for row in selected:
        batch = archive.batch([row], stats, device, cap, rng)
        source, target, condition = batch['source'], batch['target'], batch['condition']
        noise = torch.randn(1, draws, model.world.config.latent, device=device)
        output = model(source, condition, n=draws, steps=steps, noise=noise)
        null_condition = {**condition, 'active': torch.zeros_like(condition['active']), 'intensity': torch.zeros_like(condition['intensity'])}
        no_action = model(source, null_condition, n=draws, steps=steps, noise=noise)['expression']
        anchor = output['anchor']
        deterministic = model.world.decode(anchor)[:, None].expand(-1, draws, -1)
        valid_ids = torch.where(source['valid'][0])[0]
        picks = valid_ids[torch.as_tensor(rng.integers(len(valid_ids), size=draws), device=device)]
        persistence = source['x'][:, picks]
        predictions = {'model': output['expression'], 'no_action': no_action,
                       'anchor': deterministic, 'persistence': persistence,
                       'train_mean_effect': persistence + mean_effect.to(persistence)[None, None]}
        predictions.update({name: persistence + ridge_predict(batch, params)[:, None] for name, params in ridges.items()})
        actions, sources = diagnostic_candidates(archive, int(row), selected)
        action_row = int(rng.choice(actions)) if actions else None
        if action_row is not None:
            other = archive.batch([action_row], stats, device, cap, np.random.default_rng(seed + action_row))['condition']
            predictions['action_shuffle'] = model(source, other, n=draws, steps=steps, noise=noise)['expression']
            diagnostic_totals['action_shuffle_eligible_rows'] += 1
        source_row = None
        # Same-background swapping is a diagnostic only: differences may merely
        # be sampling noise. Identical measured source summaries are skipped.
        for candidate in rng.permutation(sources):
            other = archive.batch([candidate], stats, device, cap, np.random.default_rng(seed + int(candidate)))['source']
            if torch.allclose(masked_mean(source['x'], source['valid']), masked_mean(other['x'], other['valid']), rtol=1e-6, atol=1e-7):
                continue
            source_row = int(candidate)
            predictions['source_swap'] = model(other, condition, n=draws, steps=steps, noise=noise)['expression']
            diagnostic_totals['source_swap_eligible_rows'] += 1
            break
        record = {'group': str(archive.groups[row]), 'row': int(row), 'condition': str(archive.data['condition_id'][row]),
                  'family': str(archive.data['family_id'][row]), 'background': str(archive.data['background_id'][row]),
                  'active': bool(archive.data['active'][row]), 'action_shuffle_row': action_row, 'source_swap_row': source_row}
        for name in ('model', 'no_action', 'anchor', 'persistence', 'ridge', 'source_only_ridge', 'action_only_ridge',
                     'train_mean_effect', 'action_shuffle', 'source_swap'):
            values = distribution_metrics(predictions[name], target, source, matrix) if name in predictions else {
                key: [None] for key in METRICS + ('program_delta_rmse', 'program_delta_correlation', 'program_coverage_mean')}
            for key, value in values.items():
                record[name + '_' + key] = value[0]
        reconstructed = model.world.decode(model.world.normalize(model.world.encode(target)))
        observed = target['observed'] & target['valid'][..., None]
        record['oracle_reconstruction_rmse'] = float((reconstructed[observed] - target['x'][observed]).square().mean().sqrt())
        record['oracle_mean_rmse'] = float((masked_mean(reconstructed, target['valid']) - masked_mean(target['x'], target['valid']))[:, target['observed'].any(1)[0]].square().mean().sqrt())
        panel = target['observed'].any(1)[0]
        record['no_action_prediction_change_rmse'] = float((output['expression'].mean(1) - no_action.mean(1))[:, panel].square().mean().sqrt())
        for key in ('effect_self', 'effect_neighbor'):
            record[key + '_latent_rms'] = float(output[key].square().mean().sqrt()) if key in output else None
        records.append(record)
    active = [r for r in records if r['active']]
    controls = [r for r in records if not r['active']]
    _joint_components(active)
    cluster = cluster_for_protocol(archive.protocol)
    excluded = {'group', 'row', 'condition', 'family', 'background', 'active', 'action_shuffle_row', 'source_swap_row', 'joint_component'}
    if records:
        metric_keys = sorted(set(records[0]) - excluded)
    comparators = ('ridge', 'persistence', 'source_only_ridge', 'action_only_ridge', 'train_mean_effect', 'no_action', 'anchor', 'action_shuffle', 'source_swap')
    report = {
        'split': split, 'external_evaluation': external, 'source_kind': archive.source_kind,
        'endpoint_label': archive.endpoint_label, 'holdout_protocol': archive.protocol,
        'data_status': p.get('data_status', 'unspecified'), 'sample_semantics': p.get('sample_semantics', 'unspecified'),
        'synthetic_only': p.get('data_status') == 'synthetic', 'metric': 'empirical energy distance V-statistic; equal generated draw budget',
        'metric_space': 'train-standardized log1p-normalized expression on the matched measured panel',
        'generated_draws': draws, 'maximum_observed_cells': cap,
        'rows': len(records), 'active_rows': len(active), 'control_rows': len(controls),
        'groups': len({r['group'] for r in records}), 'primary_cluster_unit': cluster,
        'primary_clusters': len({r[cluster] for r in active}), 'primary_metrics': _summary(active, metric_keys, cluster),
        'macro_group': _summary(active, metric_keys, 'group'),
        'control_metrics_macro_group': _summary(controls, metric_keys, 'group'),
        'paired_bootstrap': {name: bootstrap(active, name, seed, cluster=cluster) for name in comparators},
        'delta_rmse_bootstrap': {name: bootstrap(active, name, seed, cluster=cluster, metric='delta_rmse') for name in comparators},
        'baseline_fit_source': 'original_fit_archive_train_only', 'baseline_reference_hash': p['archive_hash'],
        'baseline_notes': 'Ridge variants predict population effects added to the same source-resampled cloud; action-only excludes source/context from its effect regressor. No capacity-matched retrained neural no-action model was run.',
        'diagnostics': {**diagnostic_totals,
            'action_shuffle': 'same background, endpoint protocol, measured gene panel and descriptor masks; descriptors must differ; same dose preferred; null when no eligible candidate',
            'source_swap': 'same background and measured panel; different observed source mean; diagnostic may reflect sampling noise, not independent biological state information',
            'no_action': 'same model and same initial noise, replacing action with vehicle; not a retrained ablation',
            'oracle': 'target RNA encoded and decoded only to diagnose representation loss; unavailable at inference'},
        'statistical_limits': [
            'Primary drug metrics exclude inactive rows; controls are summarized separately.',
            'delta_rmse equals mean_rmse when subtracting the same source mean; they are not independent evidence.',
            'One-way cluster bootstrap cannot jointly correct additional crossed donor/background/shared-control dependencies.',
            'Fewer than two eligible clusters yields a null confidence interval, not evidence of success.',
            'Target and generated cells are samples within an experimental unit, not independent biological replicates.',
            'Oracle reconstruction and anchor-only predictions are diagnostic readouts, not held-out alternative models.'
        ],
        'program_semantics': p.get('program_semantics', model.world.encoder.program_semantics),
        'provenance_audit': getattr(archive, 'provenance_audit', None), 'external_audit': audit,
        'records': records,
    }
    if archive.protocol == 'joint':
        report['joint_dependency_note'] = 'Primary bootstrap conservatively joins any shared condition/family/background/group. A connected design can yield one component and no interval.'
        report['single_axis_sensitivity'] = {axis: {name: bootstrap(active, name, seed, cluster=axis) for name in comparators}
                                             for axis in ('condition', 'family', 'background', 'group')}
    return report


def _design(values, name):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError(f'{name} must be a finite two-dimensional design with rows')
    return matrix


def _validate_tolerance(rtol):
    if not 0 < rtol < 1:
        raise ValueError('rtol must be in (0, 1)')


def residual_rank_certificate(mechanism_design, nuisance_design=None, *, rtol=1e-8):
    """Measure rank before regularization, after removing nuisance directions."""
    certificate, _ = _residual_rank_and_basis(mechanism_design, nuisance_design, rtol)
    return certificate


def _residual_rank_and_basis(mechanism_design, nuisance_design, rtol):
    _validate_tolerance(rtol)
    design = _design(mechanism_design, 'mechanism_design')
    if not design.shape[1]:
        raise ValueError('mechanism_design must contain at least one column')
    raw_spectrum = np.linalg.svd(design, compute_uv=False)
    cutoff = rtol * raw_spectrum[0]
    residual = design
    nuisance_rank = 0
    if nuisance_design is not None:
        nuisance = _design(nuisance_design, 'nuisance_design')
        if len(nuisance) != len(design):
            raise ValueError('design rows must align')
        if nuisance.shape[1]:
            scales = np.max(np.abs(nuisance), axis=0)
            scaled = nuisance[:, scales > 0] / scales[scales > 0]
            left, singular, _ = np.linalg.svd(scaled, full_matrices=False)
            if singular.size:
                basis = left[:, singular > rtol * singular[0]]
                nuisance_rank = basis.shape[1]
                residual = design - basis @ (basis.T @ design)
    _, spectrum, right = np.linalg.svd(residual, full_matrices=False)
    retained = spectrum > cutoff
    rank = int(np.count_nonzero(retained))
    full_rank = rank == design.shape[1]
    return {
        'raw_rank': int(np.count_nonzero(raw_spectrum > cutoff)),
        'nuisance_rank': nuisance_rank,
        'residual_rank': rank,
        'full_column_rank_after_nuisance': full_rank,
        'residual_singular_values': spectrum.tolist(),
        'absolute_cutoff': float(cutoff),
        'residual_condition_number': float(spectrum[0] / spectrum[-1]) if full_rank else None,
    }, right[retained]


def estimability_error(training_design, proposed_rows, *, rtol=1e-8):
    """Return each proposed row's relative distance from the training row space."""
    _validate_tolerance(rtol)
    training = _design(training_design, 'training_design')
    proposed = _design(proposed_rows, 'proposed_rows')
    if training.shape[1] != proposed.shape[1] or not training.shape[1]:
        raise ValueError('design feature dimensions must match and be positive')
    _, singular, right = np.linalg.svd(training, full_matrices=False)
    return _relative_row_residual(proposed, right[singular > rtol * singular[0]])


def _relative_row_residual(proposed, basis):
    scale = np.max(np.abs(proposed), axis=1, keepdims=True)
    rows = np.divide(proposed, scale, out=np.zeros_like(proposed), where=scale > 0)
    remainder = rows - (rows @ basis.T) @ basis
    length = np.linalg.norm(rows, axis=1)
    return np.divide(np.linalg.norm(remainder, axis=1), length,
                     out=np.zeros(len(rows)), where=length > 0)


def cross_environment_estimability(training_design, target_operator, nuisance_design=None, *, rtol=1e-8):
    """Audit each target output row against the nuisance-adjusted training design.

    Both matrices must use the same ordered mechanism coordinates. Each target
    row maps mechanism coefficients to one scalar output in the target
    environment. Its relative residual is zero for a supported or zero query
    and one for a query completely outside the retained training row space,
    up to numerical precision. The rank and the projection share the cutoff
    relative to the original training design, before removing nuisance terms.
    """
    certificate, basis = _residual_rank_and_basis(training_design, nuisance_design, rtol)
    target = _design(target_operator, 'target_operator')
    if target.shape[1] != basis.shape[1]:
        raise ValueError('training and target mechanism dimensions must match')
    return {
        **certificate,
        'relative_query_residuals': _relative_row_residual(target, basis).tolist(),
    }
