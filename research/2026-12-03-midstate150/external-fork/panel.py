"""Score the shared-origin experiment in the author's public Figure S7 workbook."""
import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


book = Path('Supp_Figure_7_Source_Data.xlsx')
rows = defaultdict(lambda: defaultdict(list))
for sheet in load_workbook(book, read_only=True, data_only=True):
    for concentration, viability, name, *_ in list(sheet.values)[4:]:
        match = re.fullmatch(r'QR_(HCTbc|SW6bc)_(DT|CO)([1-4])_P4_5-Fu', name)
        if match:
            rows[match.groups()][concentration].append(float(viability))

keys = sorted(rows)
assert len(keys) == 16
doses = sorted(d for d in rows[keys[0]] if d > 0)
assert all(sorted(d for d in rows[key] if d > 0) == doses for key in keys)
pairs = list(itertools.combinations(range(len(doses)), 2))
left, right = np.asarray(pairs).T
Y = np.array([[np.mean(rows[k][d]) for d in doses] for k in keys])


def contrasts(curve):
    return curve[left] - curve[right]


def reference(i, available, weight):
    same = [j for j in available if keys[j][:2] == keys[i][:2]]
    all_line = [j for j in available if keys[j][0] == keys[i][0]]
    return weight * Y[same].mean(0) + (1 - weight) * Y[all_line].mean(0)


def score(pred, observed):
    c_pred = contrasts(pred)
    c_obs = contrasts(observed)
    best = np.flatnonzero(np.isclose(pred, pred.min(), rtol=0, atol=1e-12))
    truth = np.isclose(observed, observed.min(), rtol=0, atol=1e-12)
    regret_pairs = np.where(c_pred < 0, np.maximum(c_obs, 0),
                            np.where(c_pred > 0, np.maximum(-c_obs, 0), abs(c_obs) / 2))
    return {'diff_mse': float(np.mean((c_pred - c_obs) ** 2)),
            'hit': float(truth[best].mean()),
            'regret': float(np.mean(observed[best] - observed.min())),
            'pair_regret': float(np.mean(regret_pairs))}


def aggregate(records):
    means = {k: float(np.mean([r[k] for r in records])) for k in records[0]}
    means['diff_rmse'] = means.pop('diff_mse') ** 0.5
    return means


methods = defaultdict(list)
weights = []
predictions = []
max_swap_difference = 0.0
for i, key in enumerate(keys):
    train = [j for j in range(len(keys)) if j != i]
    same_line = [j for j in train if keys[j][0] == key[0]]
    grid = [1.0, 0.75, 0.5, 0.25, 0.0]
    def loss(w):
        return np.mean([np.mean(contrasts(reference(j, [k for k in train if k != j], w) - Y[j]) ** 2)
                        for j in same_line])
    weight = min(grid, key=loss)
    weights.append(weight)
    common = reference(i, train, 1)
    direct = reference(i, train, weight)
    # Evaluate potential source exchanges inside the same fitted fold. All these
    # sources share the observed parent and first-arm protocol.
    for j in range(len(keys)):
        if keys[j][:2] == key[:2]:
            swapped = reference(j, train, 1)
            max_swap_difference = max(max_swap_difference, float(np.max(abs(swapped - common))))
    predictions.append([common, direct])
    methods['common'].append(score(common, Y[i]))
    methods['nested_direct'].append(score(direct, Y[i]))
    methods['hindsight_common_bound'].append(score(reference(i, range(len(keys)), 1), Y[i]))

groups = sorted({key[:2] for key in keys})
scope = {}
for group in groups:
    members = [j for j, key in enumerate(keys) if key[:2] == group]
    scope['_'.join(group)] = {method: aggregate([scores[j] for j in members])
                              for method, scores in methods.items()}

with open('ena.tsv', encoding='utf-8') as f:
    biosamples = list(csv.DictReader(f, delimiter='\t'))
aliases = [r['experiment_title'].split('Raw reads: ')[-1] for r in biosamples]
barcode = [a for a in aliases if re.fullmatch(r'QR_(?:HCTbc|SW6bc)_(?:CO|DT)[1-4]_P4_ce1(?:_TR\d+)?', a)]
sample_hashes = {'s7': hashlib.sha256(book.read_bytes()).hexdigest(),
                 'ena': hashlib.sha256(Path('ena.tsv').read_bytes()).hexdigest()}
out = {'inputs': sample_hashes, 'flasks': len(keys), 'lines': sorted({k[0] for k in keys}),
       'statistics': 'Equal-weight flask MSE then square root. Dose differences and regrets use table viability units.',
       'doses': doses, 'pairs_per_flask': len(pairs), 'total_nonzero_dose_readouts': sum(len(rows[k][d]) for k in keys for d in doses),
       'per_dose_n': sorted({len(rows[k][d]) for k in keys for d in doses}),
       'ena_runs': len(biosamples), 'p4_amplicon_titles': sorted(barcode),
       'parent_amplicon_titles': sorted(a for a in aliases if re.match(r'QR_(?:HCTbc|SW6bc)_POT', a)),
       'summary': {method: aggregate(scores) for method, scores in methods.items()},
       'by_line_and_first': scope, 'direct_weights': dict(Counter(weights)),
       'four_source_permutations': 24, 'derangements_per_group': 9,
       'open_skip_shuffled_max_difference': max_swap_difference, 'formal_gate': 'same POT; midpoint technical repeat unverified; common fallback',
       'order': ['_'.join(k) for k in keys]}
np.savez('curves_and_predictions.npz', observed=Y, predictions=np.asarray(predictions),
         doses=doses, weights=weights, sources=out['order'])
Path('panel.json').write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ('flasks', 'per_dose_n', 'total_nonzero_dose_readouts', 'summary')}))
