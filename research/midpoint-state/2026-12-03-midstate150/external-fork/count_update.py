"""Test measured P1 growth by bottle using the named observed cells in Figs. 4B/5B."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


data = np.load('curves_and_predictions.npz')
pos = data['sources'].tolist()
sup = load_workbook('Supp_Data_2.xlsx', read_only=True, data_only=True)
report = {}
for line, index, day in [('HCTbc', 5, 67), ('SW6bc', 4, 37)]:
    name = Path(f'Figure_{index}_Source_Data.xlsx')
    published = load_workbook(name, read_only=True, data_only=True)[f'Figure_{index}B']
    rows = list(published.values)
    assert rows[1][0] == 'Observed Population Sizes' and rows[3][1].strip() == 'Replicate'
    counts = {r[1]: r[2] for r in rows[4:] if r[0] == day}
    assert set(counts) == {f'DT{k}' for k in range(1,5)}
    unnamed = [r[1] for r in sup[line + '_Population_Data'].values if r[0] == day]
    assert sorted(unnamed) == sorted(counts.values())
    x = np.log([counts[f'DT{k}'] for k in range(1, 5)])
    y = data['observed'][[pos.index(f'{line}_DT_{k}') for k in range(1, 5)]]
    score = {method: [] for method in ['skip', 'P1', 'wrong_P1']}
    arrays = {}
    max_refit = 0.0
    for i in range(4):
        tr = np.arange(4) != i
        mu, sd = x[tr].mean(), x[tr].std()
        z = (x - mu) / sd
        slope = z[tr] @ (y[tr] - y[tr].mean(0)) / (sum(z[tr]**2) + 4)
        pred = y[tr].mean(0) + np.outer(z, slope)
        design = np.c_[np.ones(4), z]
        alt = design @ np.linalg.solve(design[tr].T @ design[tr] + np.diag([0, 4]), design[tr].T @ y[tr])
        max_refit = max(max_refit, float(np.max(abs(alt - pred))))
        for key, values in [('skip', [y[tr].mean(0)]), ('P1', [pred[i]]), ('wrong_P1', pred[tr])]:
            errors = []
            for curve in values:
                residual = curve - y[i]
                errors.extend((residual[a] - residual[b])**2 for a, b in itertools.combinations(range(y.shape[1]), 2))
            score[key].append(np.mean(errors))
            arrays[f'{i}_{key}'] = values
    assert max_refit < 1e-10
    np.savez('count-predictions-' + line + '.npz', **arrays)
    report[line] = {'P1_day': day, 'counts_by_flask': counts, 'days_source_sha256': hashlib.sha256(name.read_bytes()).hexdigest(),
                    'n_flasks': 4, 'refit_max_abs': max_refit,
                    'diff_rmse': {k: float(np.sqrt(np.mean(v))) for k, v in score.items()}}
Path('count-update.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
