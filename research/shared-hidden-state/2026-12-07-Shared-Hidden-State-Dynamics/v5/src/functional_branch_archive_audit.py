"""Retrospective paired audit of archived functional branch predictions."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def audit(path):
    with np.load(path, allow_pickle=False) as z:
        y, group, stage = z['truth'], z['ids'], z['stage']
        index = z['row']
        assert np.all(group[::2] != group[1::2]) and np.all(stage[::2] == stage[1::2])
        pairs = np.triu_indices(y.shape[1], 1)

        def contrast(values):
            return values[:, pairs[0]] - values[:, pairs[1]]

        def interaction(values):
            projected = contrast(values)
            return projected[::2] - projected[1::2]

        def cost(prediction):
            choices = np.isclose(prediction, prediction.max(1, keepdims=True), rtol=0, atol=1e-10)
            return y.max(1) - (choices * y).sum(1) / choices.sum(1), choices

        def mean_by_lineage(values, lineage, exclude=None):
            return float(np.mean([np.mean([values[(lineage == identity) & (stage == phase)].mean()
                                         for phase in np.unique(stage[lineage == identity])])
                                  for identity in np.unique(lineage) if identity != exclude]))

        residual = interaction(y - z['common'])
        rows = []
        for seed in (341, 342):
            branch = z[f'branch_open_{seed}']
            branch_cost, first = cost(branch)
            correction = interaction(branch - z['common'])
            for control in ('branch_skip', 'branch_swap', 'endpoint_open', 'direct_open'):
                base_cost, second = cost(z[f'{control}_{seed}'])
                delta = branch_cost - base_cost
                rows.append(dict(seed=seed, control=control, top_set_changes=int(np.any(first != second, axis=1).sum()),
                                 regret_difference=mean_by_lineage(delta, group),
                                 leave_lineage_out_evaluation=[mean_by_lineage(delta, group, lineage)
                                                            for lineage in np.unique(group)]))
            rows.append(dict(seed=seed, control='common',
                             interaction_residual_mse=float(np.square(residual).mean()),
                             correction_energy=float(np.square(correction).mean()),
                             correction_alignment=float(np.mean(correction * residual)),
                             interaction_mse_changed=float(np.square(residual - correction).mean() - np.square(residual).mean())))
        return dict(archive_sha256=sha256(path.read_bytes()).hexdigest(), unique_lineages=len(np.unique(group)),
                    unique_menus=len(np.unique(index)), evaluations=len(y), metrics=rows)


if __name__ == '__main__':
    folder, output = map(Path, sys.argv[1:])
    results = {source: audit(folder / f'{source}.npz') for source in ('CHLA9', 'A673')}
    output.write_text(json.dumps(results, indent=2) + '\n')
