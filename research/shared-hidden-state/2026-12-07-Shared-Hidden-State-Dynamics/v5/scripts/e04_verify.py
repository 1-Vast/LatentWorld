"""Verify the masked input and checkpoint resume contracts on the active GPU."""
import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from e04_model import MaskedCellEncoder
from e04_train import Sampler, isolated_view, split_indices


def equal(x, y):
    if isinstance(x, torch.Tensor):
        return torch.equal(x, y)
    if isinstance(x, np.ndarray):
        return np.array_equal(x, y)
    if isinstance(x, Mapping):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(equal(i, j) for i, j in zip(x, y))
    return x == y


def isolated_split(meta, key):
    groups = [set(meta[key][meta['split'] == split]) for split in range(3)]
    return all(groups[i].isdisjoint(groups[j]) for i, j in [(0, 1), (0, 2), (1, 2)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    atlas, results, evidence = [args.root / item for item in ('data', 'results', 'evidence')]
    evidence.mkdir(exist_ok=True)
    files = [torch.load(results / arm / 'latest.pt', map_location='cpu', weights_only=False) for arm in ('smoke', 'smoke_continuous')]
    keys = ('step', 'model', 'optimizer', 'seen', 'config', 'training', 'data')
    resume = {key: equal(files[0][key], files[1][key]) for key in keys}
    assert all(resume.values()), resume
    resume['step'] = files[0]['step']
    resume['gpu_count'] = torch.cuda.device_count()
    (evidence / 'resume_validation.json').write_text(json.dumps(resume, indent=2) + '\n', encoding='utf-8')

    meta = dict(np.load(atlas / 'metadata.npz'))
    train = split_indices(meta, 0, 20261208, 100000)
    rows = Sampler(train, meta, 640, 19).at(713)
    sharding = [np.array_split(rows, world) for world in (1, 2, 4)]
    sharding_ok = all(len(set(map(len, shards))) == 1 and np.array_equal(rows, np.concatenate(shards)) for shards in sharding)
    expression = np.load(atlas / 'expression.npy', mmap_mode='r')[rows[:64]]
    x = torch.as_tensor(expression, device='cuda').float()
    torch.manual_seed(46)
    visible = torch.rand(x.shape, device='cuda') > .4
    model = MaskedCellEncoder(x.shape[1]).cuda()
    altered = x + (~visible) * 5
    mask_ok = torch.equal(model.encode(x, visible), model.encode(altered, visible))
    isolated = torch.allclose(isolated_view((x.expm1() * 2).log1p(), visible), isolated_view(x, visible), rtol=2e-5, atol=2e-5)
    history = [json.loads(line) for line in (results / 'smoke' / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    checks = {'masked_input_encoder_invariant': mask_ok,
              'jepa_view_invariant_to_common_library_factor': isolated,
              'simulated_1_2_4_rank_shard_preserves_batch': sharding_ok,
              'sample_and_donor_splits_disjoint': all(isolated_split(meta, key) for key in ('sample', 'donor')),
              'mini_batch_decreased_objective': history[-1]['train_objective_batch'] < history[1]['train_objective_batch']}
    assert all(checks.values()), checks
    checks['real_gpu_count'] = torch.cuda.device_count()
    (evidence / 'smoke_contract.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'resume': resume, 'checks': checks}))


if __name__ == '__main__':
    main()
