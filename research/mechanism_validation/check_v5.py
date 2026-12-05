"""Check existing v5 outputs and the neighbor sign symmetry with abstract tensors."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.world.config import WorldConfig
from src.world.transition import ProgramAnchoredTransition


@torch.no_grad()
def neighbor_sign_symmetry():
    torch.manual_seed(24)
    config = WorldConfig(genes=8, groups=2, width=8, latent=4, heads=2,
                         neighbors=1, action_dim=3, spatial_effect=True)
    model = ProgramAnchoredTransition(config).eval()
    state = torch.randn(2, 5, config.latent)
    coords = torch.randn(2, 5, 2)
    action = torch.randn(2, 1, config.action_dim)
    valid = torch.ones(2, 5, dtype=torch.bool)
    programs = state[..., :config.groups]
    visible = torch.ones_like(programs, dtype=torch.bool)

    def readouts():
        endpoint = model(state, valid, action, torch.zeros_like(action), coords=coords)
        static, _ = model.predict_programs(programs, visible, valid, coords)
        return endpoint['delta_neighbor'], endpoint['mean'], static

    initial = readouts()
    model.neighbor_action[-1].weight.neg_()
    model.neighbor_action[-1].bias.neg_()
    model.neighbor_program.neg_()
    flipped = readouts()
    changes = [float((a - b).abs().max()) for a, b in zip(initial, flipped)]
    assert initial[0].abs().max() > 0
    assert changes[:2] == [0, 0] and changes[2] > 0
    return {'original_neighbor_max_abs': float(initial[0].abs().max()),
            'neighbor_output_change': changes[0], 'endpoint_mean_change': changes[1],
            'static_output_change': changes[2], 'torch': str(torch.__version__)}


def source_swap():
    phase = PROJECT / 'research' / 'phase4_r2' / 'results' / 'continuation'
    arms = ('reactome_biological_anchor_ridge', 'reactome_biological_anchor_ridge_source_swap')
    group_keys = ('study', 'axis', 'fold', 'stage_pair', 'seed', 'donor', 'group')
    differences = defaultdict(lambda: defaultdict(list))
    windows = defaultdict(set)
    for path in sorted(phase.glob('r23_reactome_*/rows.csv')):
        pairs = defaultdict(dict)
        with path.open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if row['arm'] in arms:
                    pairs[tuple(row[key] for key in group_keys)][row['arm']] = float(row['rmse'])
        for (study, axis, fold, stage, _, donor, group), scores in pairs.items():
            if arms[1] in scores:
                differences[study, axis][donor].append(scores[arms[1]] - scores[arms[0]])
                windows[study, axis].add((fold, stage, donor, group))
    result = {}
    for setting, donor_deltas in sorted(differences.items()):
        per_donor = [mean(rows) for rows in donor_deltas.values()]
        result['/'.join(setting)] = {'paired_donors': len(per_donor), 'matched_windows': len(windows[setting]),
                                     'rmse_change': mean(per_donor),
                                     'donors_worse_after_swap': sum(delta > 0 for delta in per_donor)}
    assert len(result) == 4
    return result


if __name__ == '__main__':
    result = {'neighbor_sign_symmetry': neighbor_sign_symmetry(), 'archived_source_swap': source_swap()}
    print(json.dumps(result, indent=2, allow_nan=False))
