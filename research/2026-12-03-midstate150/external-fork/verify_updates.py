"""Verify P1/P2 from the source XML and independently refit the scalar predictors."""
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

symbols = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
path = Path('Supp_Data_2.xlsx')
results = json.loads(Path('updates.json').read_text())
curves = np.load('curves_and_predictions.npz')
predicted = np.load('update-predictions.npz')
max_entropy_diff = 0
max_prediction_diff = 0
cols = 'BCDEFGHI'


def ridge(x, y, q):
    mu = x.mean()
    sigma = x.std()
    if sigma < 1e-12:
        return y.mean(0)
    X = np.c_[np.ones(len(x)), (x - mu) / sigma]
    beta = np.linalg.solve(X.T @ X + np.diag([0., 4.]), X.T @ y)
    return np.array([1, (q - mu) / sigma]) @ beta


with ZipFile(path) as book:
    for line, sheet in [('HCTbc', 2), ('SW6bc', 4)]:
        mass = defaultdict(int)
        xlogx = defaultdict(float)
        with book.open(f'xl/worksheets/sheet{sheet}.xml') as stream:
            for event, row in ET.iterparse(stream, events=['end']):
                if row.tag != symbols + 'row':
                    continue
                if row.get('r') != '1':
                    for cell in row.findall(symbols + 'c'):
                        col = cell.get('r').rstrip('0123456789')
                        value = cell.findtext(symbols + 'v')
                        if col in cols and value:
                            n = int(float(value))
                            if n > 0:
                                mass[col] += n
                                xlogx[col] += n * math.log(n)
                row.clear()
        measured = np.array([math.log(mass[c]) - xlogx[c]/mass[c] for c in cols]).reshape(4, 2)
        reference = np.array([results['measured_entropy'][line][f'DT{n}_P{p}']
                              for n in range(1, 5) for p in (1, 2)]).reshape(4, 2)
        max_entropy_diff = max(max_entropy_diff, abs(measured - reference).max())
        y = curves['observed'][[curves['sources'].tolist().index(f'{line}_DT_{n}') for n in range(1, 5)]]
        for i in range(4):
            others = [k for k in range(4) if k != i]
            p1, p2 = measured.T
            measured_p1 = [ridge(p1[others], y[others], z) for z in p1]
            measured_p2 = [ridge(p2[others], y[others], z) for z in p2]
            generated_p2 = [ridge(p2[others], y[others], ridge(p1[others], p2[others], z)) for z in p1]
            for label, pred, inds in [('measured_P1_direct', measured_p1, [i]),
                                      ('wrong_P1_direct', measured_p1, others),
                                      ('measured_P2_restart', measured_p2, [i]),
                                      ('wrong_measured_P2', measured_p2, others),
                                      ('predicted_P2', generated_p2, [i]),
                                      ('wrong_predicted_P2', generated_p2, others)]:
                arr = predicted[f'{line}_{i+1}_{label}']
                max_prediction_diff = max(max_prediction_diff, abs(np.array(pred)[inds] - arr).max())
assert max_entropy_diff < 1e-8 and max_prediction_diff < 1e-7
receipt = {'entropy_max_abs': max_entropy_diff, 'prediction_refit_max_abs': max_prediction_diff,
           'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
           'measured_early_inputs': 16, 'nonzero_doses': 8, 'independent_flasks': 8}
Path('updates-verification.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
