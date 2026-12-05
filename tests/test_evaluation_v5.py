"""Metric meaning, negative-control eligibility, and held-out data isolation."""
import numpy as np
import pytest
import torch
from src.tasks.rna_evaluation import (energy, distribution_metrics, fit_ridge, ridge_predict,
                                  bootstrap, cluster_for_protocol, diagnostic_candidates,
                                  audit_external, evaluate, estimability_error,
                                  residual_rank_certificate, cross_environment_estimability)
from src.world.data import Archive, GeneStats
from validation.synthetic import make


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(2)
    torch.manual_seed(23)


def _cloud(x):
    return {'x': x, 'valid': torch.ones(x.shape[:2], dtype=torch.bool),
            'observed': torch.ones_like(x, dtype=torch.bool)}


def test_metrics_have_distinct_variance_and_effect_correlation_meaning():
    source = _cloud(torch.tensor([[[0., 0.], [0., 0.]]]))
    target = _cloud(torch.tensor([[[1., 3.], [3., 1.]]]))
    prediction = torch.tensor([[[2., 2.], [2., 2.]]])
    result = distribution_metrics(prediction, target, source, torch.eye(2))
    assert result['mean_rmse'] == result['delta_rmse'] == [0.]
    assert result['variance_rmse'] == [1.]
    assert result['delta_correlation'] == [None]
    assert result['energy'][0] > 0 and result['program_delta_rmse'] == [0.]
    torch.testing.assert_close(energy(target['x'][0], target['x'][0]), torch.tensor(0.))


def test_unmeasured_genes_do_not_enter_metrics():
    source = _cloud(torch.randn(1, 4, 3))
    target = _cloud(torch.randn(1, 5, 3))
    source['observed'][..., 2] = False
    source['x'][..., 2] = float('nan')
    prediction = torch.randn(1, 6, 3)
    prediction[..., 2] = float('nan')
    report = distribution_metrics(prediction, target, source)
    assert np.isfinite(report['energy'][0])
    source['observed'].fill_(False)
    with pytest.raises(ValueError, match='common fully measured'):
        distribution_metrics(prediction, target, source)


def test_ridge_ignores_heldout_targets_and_feature_ablations_are_real(tmp_path):
    make(tmp_path)
    archive = Archive(tmp_path / 'endpoint.npz', 'endpoint')
    stats = GeneStats.fit(archive)
    fitted = fit_ridge(archive, stats, 'cpu', 8, 24, 17)
    archive.data['target_x'][archive.splits != 'train'] += 10000
    refitted = fit_ridge(archive, stats, 'cpu', 8, 24, 17)
    for x, y in zip(fitted, refitted):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    batch = archive.batch(archive.indices('test')[:2], stats, 'cpu', 24)
    source_only = fit_ridge(archive, stats, 'cpu', 8, 24, 17, mode='source_only')
    action_only = fit_ridge(archive, stats, 'cpu', 8, 24, 17, mode='action_only')
    changed_action = {**batch, 'condition': {**batch['condition'], 'intensity': batch['condition']['intensity'] + 50}}
    torch.testing.assert_close(ridge_predict(batch, source_only), ridge_predict(changed_action, source_only))
    changed_source = {**batch, 'source': {**batch['source'], 'x': batch['source']['x'] + 100,
                                        'context': batch['source']['context'] + 100}}
    torch.testing.assert_close(ridge_predict(batch, action_only), ridge_predict(changed_source, action_only))


def test_bootstrap_clusters_follow_holdout_not_number_of_rows():
    records = [{'group': f'g{i}', 'condition': 'a' if i < 3 else 'b',
                'model_energy': float(i), 'ridge_energy': 1.} for i in range(6)]
    result = bootstrap(records, 'ridge', cluster='condition')
    assert result['clusters'] == 2 and result['cluster_unit'] == 'condition'
    assert bootstrap(records[:3], 'ridge', cluster='condition') is None
    assert cluster_for_protocol('cold_family') == 'family'
    assert cluster_for_protocol('cold_context') == 'background'


def test_shuffle_needs_genuinely_different_descriptors_and_compatible_panel(tmp_path):
    make(tmp_path)
    archive = Archive(tmp_path / 'endpoint.npz', 'endpoint')
    selected = archive.indices('test')
    row = int(selected[archive.data['active'][selected]][0])
    actions, sources = diagnostic_candidates(archive, row, selected)
    assert actions and sources
    assert all(archive.data['background_id'][j] == archive.data['background_id'][row] for j in actions)
    assert all(not np.array_equal(archive.data['action_structure_x'][j], archive.data['action_structure_x'][row]) for j in actions)
    for j in selected:
        archive.data['action_structure_x'][j] = archive.data['action_structure_x'][row]
    assert diagnostic_candidates(archive, row, selected)[0] == []


def test_external_audit_rejects_cross_role_population_leak(tmp_path):
    make(tmp_path)
    reference = Archive(tmp_path / 'endpoint.npz', 'endpoint')
    external = Archive(tmp_path / 'endpoint.npz', 'endpoint')
    # Original held-out rows do not overlap fit/selection populations.
    audit_external({}, external, reference, 'test')
    test_row, train_row = external.indices('test')[0], reference.indices('train')[0]
    external.target_ids[test_row] = reference.sources[train_row]
    with pytest.raises(ValueError, match='source or target populations'):
        audit_external({}, external, reference, 'test')


def test_evaluate_returns_null_ineligible_diagnostics_and_requires_reference(tmp_path, monkeypatch):
    from src.world.config import WorldConfig
    from src.world.model import LatentWorld
    from src.world.action import ActionConfig
    from src.world.action import ConditionedExperiment
    from src.world.training import file_hash
    make(tmp_path)
    data = tmp_path / 'endpoint.npz'
    archive = Archive(data, 'endpoint')
    # Give each held-out source a unique background: no eligible shuffles/swaps.
    payload = {key: value.copy() for key, value in archive.data.items()}
    payload['background_id'] = payload['background_id'].astype('U32')
    for row in archive.indices('test'):
        payload['background_id'][row] = 'xx' + str(row)
    np.savez_compressed(data, **payload)
    archive = Archive(data, 'endpoint')
    stats = GeneStats.fit(archive)
    config = WorldConfig.small(archive.genes, context_dim=archive.context_dim, paired_dim=2)
    world = LatentWorld(config)
    world.calibrated.fill_(True)
    model = ConditionedExperiment(world, ActionConfig(archive.action_blocks, dim=config.action_dim), archive.source_kind).eval()
    # A paired-pretrained parent retains its axes after fitting on this RNA-only archive.
    metadata = {'schema': {**archive.schema(), 'paired_names': ['M1','M2']}, 'archive_hash': file_hash(data), 'data_status': 'synthetic',
                'sample_semantics': 'exchangeable_centered_population', 'program_semantics': world.encoder.program_semantics}
    monkeypatch.setattr('src.world.training.load_experiment', lambda *args: (model, metadata, stats))
    report = evaluate('unused.pt', data, cap=24, draws=8, steps=1)
    assert report['synthetic_only'] and report['primary_cluster_unit'] == 'condition'
    assert all(row['action_shuffle_energy'] is None and row['source_swap_energy'] is None for row in report['records'])
    assert report['paired_bootstrap']['action_shuffle'] is None
    assert report['baseline_fit_source'] == 'original_fit_archive_train_only'
    assert 'oracle_reconstruction_rmse' in report['primary_metrics']
    external = tmp_path / 'external.npz'
    payload['target_x'][archive.indices('train')] += 5000
    np.savez_compressed(external, **payload)
    with pytest.raises(ValueError, match='reference-data'):
        evaluate('unused.pt', external, cap=24, draws=8, steps=1)
    with pytest.raises(ValueError, match='exact original'):
        evaluate('unused.pt', external, reference_data=external)
    external_report = evaluate('unused.pt', external, cap=24, draws=8, steps=1, reference_data=data)
    assert external_report['external_evaluation']
    assert external_report['external_audit']['group_and_population_audit'] == 'passed'
    for original, heldout in zip(report['records'], external_report['records']):
        for name in ('ridge', 'source_only_ridge', 'action_only_ridge', 'train_mean_effect'):
            assert original[name + '_energy'] == heldout[name + '_energy']
    payload['paired_names'] = np.array(['M2','M1'])
    payload['paired_x'] = np.zeros((*payload['source_valid'].shape,2),dtype='f')
    payload['paired_mask'] = np.broadcast_to(payload['source_valid'][...,None],payload['paired_x'].shape)
    np.savez_compressed(external, **payload)
    with pytest.raises(ValueError, match='schema'):
        evaluate('unused.pt', external, reference_data=data)


def test_identifiability_removes_scaled_nuisance():
    mechanism = np.array([[1., 1.], [1., 0.], [0., 1.]])
    for scale in (1e-10, 1., 1e10):
        nuisance = mechanism * [scale, 1 / scale]
        result = residual_rank_certificate(mechanism, nuisance)
        assert result['raw_rank'] == result['nuisance_rank'] == 2
        assert result['residual_rank'] == 0
    assert residual_rank_certificate(mechanism, np.zeros((3, 1)))['residual_rank'] == 2
    np.testing.assert_allclose(estimability_error([[1., 0.]], [[1., 0.], [0., 1e-300], [0., 0.]]), [0., 1., 0.])


def test_cross_environment_support_uses_nuisance_adjusted_rank_cutoff():
    training = [[1., 0., 0.], [0., 1e-4, 0.], [0., 0., 1e-10]]
    nuisance = [[1.], [0.], [0.]]
    target = [[0., 1., 0.], [0., 0., 1.], [1., 1., 0.], [0., 0., 0.]]
    result = cross_environment_estimability(training, target, nuisance)
    assert result['raw_rank'] == 2
    assert result['nuisance_rank'] == result['residual_rank'] == 1
    np.testing.assert_allclose(result['relative_query_residuals'], [0., 1., 2**-0.5, 0.])
    with pytest.raises(ValueError, match='mechanism dimensions'):
        cross_environment_estimability(training, [[1., 0.]])
