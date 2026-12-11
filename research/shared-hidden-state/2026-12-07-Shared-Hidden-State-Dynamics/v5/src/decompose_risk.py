"""Separate direction, magnitude and readout failure using stored MSE identities."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1] / 'evidence'
rows = []
for path in sorted(root.glob('natural_*.json')):
    data = json.loads(path.read_text(encoding='utf-8'))['summary']
    for task in ('absolute', 'disjoint_delta'):
        for role in ('development', 'historical_dev'):
            chosen = [r for r in data if r['transition'] == 'bptt' and r['fraction'] == 1
                      and r['task'] == task and r['role'] == role]
            if not chosen:
                continue
            baseline = mean(r['mse']['common'] for r in chosen)
            arms = {}
            for arm in ('observed', 'predicted', 'rollout'):
                energy = mean(r['energy'][arm] for r in chosen)
                alignment = mean(r['alignment'][arm] for r in chosen)
                actual = mean(r['mse'][arm] for r in chosen)
                assert abs(baseline + energy - 2 * alignment - actual) < 1e-9
                arms[arm] = {'mse': actual, 'energy': energy, 'alignment': alignment,
                             'normalized_alignment': alignment / (energy * baseline) ** .5 if energy else None,
                             'fixed_blend': {str(w): baseline + w*w*energy - 2*w*alignment
                                             for w in (.25, .5, .75, 1.)}}
            rows.append(dict(arm=path.stem.removeprefix('natural_'), role=role, task=task,
                             common_mse=baseline, comparison=arms))
(root / 'risk_decomposition.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
