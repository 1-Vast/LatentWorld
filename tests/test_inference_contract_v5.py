"""Public inference regressions for measured-program support and shared-noise MCSE."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.drug.action import ActionConfig
from src.drug.model import ConditionedExperiment
from src.drug.screening import _rank_groups, screen
from src.world.config import WorldConfig
from src.world.data import Archive, GeneStats
from src.world.inference import predict, predict_spatial
from src.world.model import LatentWorld
from src.world.training import FORMAT, save
from src.world.trajectory import predict_rollout


def _checkpoint(path, schema, anchored=True):
    # Small initialized numerical fixture; no training/effect claim is involved.
    torch.manual_seed(11)
    config = WorldConfig.small(4, groups=2, latent=4, width=16, heads=4,
                              action_dim=4, encoder_depth=1, context_depth=1,
                              flow_depth=1, decoder_depth=1, slots=2,
                              neighbors=2, anchor_programs=anchored)
    matrix = [[1., 0.], [1., 0.], [0., 1.], [0., 1.]]
    world = LatentWorld(config, program_matrix=matrix)
    world.calibrated.fill_(True)
    action = ActionConfig({'structure': 2}, dim=4, heads=1, depth=1)
    model = ConditionedExperiment(world, action)
    stats = GeneStats(np.zeros(4), np.ones(4), np.ones(4, dtype=np.int64))
    save(path, {'format': FORMAT, 'stage': 'endpoint',
                'world_config': config.to_dict(), 'action_config': action.to_dict(),
                'gene_groups': world.encoder.gene_groups.tolist(), 'program_matrix': matrix,
                'world_state': world.state_dict(), 'action_state': model.action_encoder.state_dict(),
                'schema': schema, 'stats': stats.state(), 'data_status': 'numerical_fixture'})
    return stats


@pytest.fixture
def query_case(tmp_path):
    x = np.tile(np.array([[1., 2., 3., 4.], [2., 3., 4., 5.], [3., 4., 5., 6.]], 'f'), (2, 1, 1))
    data = {'source_x': x, 'source_observed': np.ones((2, 4), bool),
            'source_valid': np.ones((2, 3), bool), 'feature_names': np.array(['g0', 'g1', 'g2', 'g3']),
            'expression_unit': np.array('log1p_normalized'), 'source_kind': np.array('contemporaneous_control'),
            'endpoint_label': np.array('fixture_endpoint'), 'species': np.array('abstract'),
            'observation_unit': np.array('cell'), 'dose_unit': np.array('abstract'),
            'active': np.ones(2, bool), 'intensity': np.ones(2, 'f'),
            'action_version': np.array('fixture-v1'), 'action_structure_x': np.array([[1., 0.], [0., 1.]], 'f'),
            'action_structure_mask': np.ones((2, 2), bool), 'action_structure_names': np.array(['d0', 'd1']),
            'coords': np.tile(np.array([[0., 0.], [1., 0.], [0., 1.]], 'f'), (2, 1, 1)),
            'coordinate_unit': np.array('abstract'), 'query_id': np.array(['q0', 'q1']),
            'program_matrix': np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]], 'f'),
            'program_names': np.array(['p0', 'p1']), 'program_source': np.array('numerical_fixture')}
    query = tmp_path / 'query.npz'
    np.savez(query, **data)
    schema = Archive(query, 'query').schema()
    checkpoint = tmp_path / 'model.pt'
    stats = _checkpoint(checkpoint, schema)
    return tmp_path, data, schema, checkpoint, stats


@pytest.mark.parametrize('entry', ['predict', 'spatial', 'screen'])
def test_public_inference_rejects_missing_program_with_unchanged_schema(query_case, entry):
    directory, original, schema, checkpoint, _ = query_case
    missing = {key: value.copy() for key, value in original.items()}
    # Only the second row loses program 1. Its gene/program names and all other
    # schema fields stay valid, so this must not pass via schema equality alone.
    missing['source_observed'][1, 2:] = False
    missing['source_x'][1, :, 2:] = np.nan
    query = directory / 'missing.npz'
    np.savez(query, **missing)
    assert Archive(query, 'query').schema() == schema

    def invoke(path, model_path=checkpoint):
        out = directory / (entry + '.npz' if entry != 'screen' else 'screen.json')
        if entry == 'predict':
            return predict(model_path, path, out, draws=3, steps=1, batch_size=1)
        if entry == 'spatial':
            return predict_spatial(model_path, path, out, allow_experimental=True)
        return screen([model_path], path, {'mode': 'signed_effect', 'weights': {'g0': 1.}},
                      out, draws=3, steps=1, repeats=2, batch_size=1)

    with pytest.raises(ValueError, match='completely unobserved program'):
        invoke(query)

    partial = {key: value.copy() for key, value in missing.items()}
    partial['source_observed'][1, 2] = True
    partial['source_x'][1, :, 2] = original['source_x'][1, :, 2]
    partial_path = directory / 'partial.npz'
    np.savez(partial_path, **partial)
    assert Archive(partial_path, 'query').schema() == schema
    assert invoke(partial_path)

    # An explicitly unanchored ablation has no fixed-program baseline to guard.
    unanchored = directory / 'unanchored.pt'
    _checkpoint(unanchored, schema, anchored=False)
    assert invoke(query, unanchored)


def test_screen_mcse_retains_shared_noise_member_covariance(query_case, monkeypatch):
    directory, _, schema, _, stats = query_case
    paths = [directory / 'positive.pt', directory / 'negative.pt']
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i]))  # Distinct contents for the ensemble audit.

    class AntitheticMember:
        def __init__(self, sign):
            self.sign = sign
            self.world = SimpleNamespace(config=SimpleNamespace(latent=4, anchor_programs=False))

        def __call__(self, source, condition, n, steps, noise):
            # Opposite members use the same repeat noise. Individual member
            # means vary, but their ensemble score is exactly noise-cancelled.
            effect = self.sign * noise[..., 0].double() * condition['active'][:, None]
            expression = (100. + effect[..., None]).expand(-1, -1, 4)
            return {'expression': expression}

    def load(path, device):
        sign = 1. if path == paths[0] else -1.
        return AntitheticMember(sign), {'schema': schema, 'data_status': 'numerical_fixture'}, stats

    monkeypatch.setattr('src.drug.screening.load_experiment', load)
    result = screen(paths, directory / 'query.npz', {'mode': 'signed_effect', 'weights': {'g0': 1.}},
                    directory / 'ensemble.json', draws=4, steps=1, repeats=4)
    for record in result['records']:
        assert abs(record['score_mean']) < 1e-12
        assert record['mc_standard_error'] < 1e-12
        assert record['predicted_cell_score_sd'] > 0.
    assert 'common-noise coupling' in result['uncertainty_semantics']['predicted_cell_score_sd']
    assert 'not identified biological single-cell effect' in result['uncertainty_semantics']['predicted_cell_score_sd']


@pytest.mark.parametrize('entry', ['predict', 'spatial', 'screen'])
def test_endpoint_entry_requires_independent_query_steps(query_case, entry):
    directory, data, _, checkpoint, _ = query_case
    query = directory / 'schedule.npz'
    out = directory / ('result.json' if entry == 'screen' else 'result.npz')
    data.update(event=np.array([1, 1]), elapsed_hours=np.array([12., 12.]),
                trajectory_id=np.array(['path', 'path']), step_index=np.array([0, 1]))

    def invoke():
        if entry == 'predict':
            return predict(checkpoint, query, out, draws=3, steps=1)
        if entry == 'spatial':
            return predict_spatial(checkpoint, query, out, allow_experimental=True)
        return screen(checkpoint, query, {'weights': {'g0': 1.}}, out, draws=3, steps=1, repeats=2)

    np.savez(query, **data)
    with pytest.raises(ValueError, match='use rollout'):
        invoke()
    assert not out.exists()
    data.update(trajectory_id=np.array(['path-a', 'path-b']), step_index=np.array([0, 0]))
    np.savez(query, **data)
    assert invoke()


@pytest.mark.parametrize(('changes', 'together'), [
    ({'source_time_hours': [np.nan, np.nan]}, True),
    ({'source_time_hours': [np.nan, 0.]}, False),
    ({'elapsed_hours': [12., 24.]}, False),
    ({'source_id': ['population-a', 'population-b']}, False),
    ({'source_sample_id': ['sample-a', 'sample-b']}, False),
    ({'dataset_id': ['study-a', 'study-b']}, False),
])
def test_screen_compares_same_source_and_clock(query_case, changes, together):
    directory, data, _, _, _ = query_case
    data.update(dataset_id=np.array('study'), source_id=np.array(['pop', 'pop']),
                source_sample_id=np.array(['s', 's']), event=np.array([1, 1]),
                elapsed_hours=np.array([12., 12.]), intensity=np.array([0.5, 1.], dtype='f'))
    data.update({key: np.asarray(value) for key, value in changes.items()})
    query = directory / 'comparison.npz'
    np.savez(query, **data)
    left, right = _rank_groups(Archive(query, 'query'))
    assert (left == right) == together


def test_screen_records_known_and_unknown_clock_hours(query_case):
    directory, data, _, checkpoint, _ = query_case
    data.update(source_time_hours=np.array([np.nan, 0.]), event=np.array([1, 1]), elapsed_hours=np.array([12., 24.]))
    query = directory / 'timed.npz'
    np.savez(query, **data)
    result = screen(checkpoint, query, {'weights': {'g0': 1.}}, directory / 'timed.json', draws=3, steps=1, repeats=2)
    times = {r['query_id']: (r['source_time_hours'], r['elapsed_hours']) for r in result['records']}
    assert times == {'q0': (None, 12.), 'q1': (0., 24.)}


def test_rollout_rejects_different_physical_sources_with_identical_rna(query_case):
    directory, data, _, checkpoint, _ = query_case
    query, out = directory / 'schedule.npz', directory / 'rollout.npz'
    data.update(trajectory_id=np.array(['path', 'path']), step_index=np.array([0, 1]),
                event=np.array([1, 1]), elapsed_hours=np.array([12., 12.]), dataset_id=np.array('study'),
                source_id=np.array('start'), source_sample_id=np.array(['sample-a', 'sample-b']))
    np.savez(query, **data)
    with pytest.raises(ValueError, match='source_sample_id'):
        predict_rollout(checkpoint, query, out)
    assert not out.exists()
    data['source_sample_id'] = np.array('sample-a')
    np.savez(query, **data)
    assert predict_rollout(checkpoint, query, out)['steps'] == 2
