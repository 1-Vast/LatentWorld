"""Recompute all stored dose curves from the source XLSX with a second reader."""
import csv
import hashlib
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np


def xlsx_rows(workbook):
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with ZipFile(workbook) as doc:
        strings = [''.join(s.itertext()) for s in ET.fromstring(doc.read('xl/sharedStrings.xml'))]
        for sheet in (1, 2):
            for row in ET.fromstring(doc.read(f'xl/worksheets/sheet{sheet}.xml')).iter(ns + 'row'):
                values = {}
                for cell in row:
                    v = cell.find(ns + 'v')
                    if v is None:
                        continue
                    key = re.sub(r'[0-9]', '', cell.attrib['r'])
                    values[key] = strings[int(v.text)] if cell.get('t') == 's' else float(v.text)
                yield values


stored = np.load('curves_and_predictions.npz')
truth = defaultdict(list)
for row in xlsx_rows('Supp_Figure_7_Source_Data.xlsx'):
    m = re.fullmatch(r'QR_(HCTbc|SW6bc)_(DT|CO)([1-4])_P4_5-Fu', str(row.get('C')))
    if m and row['A'] > 0:
        truth[('_'.join(m.groups()), row['A'])].append(row['B'])

sources = stored['sources'].tolist()
doses = stored['doses'].tolist()
y = np.array([[sum(truth[(src, dose)]) / len(truth[(src, dose)]) for dose in doses] for src in sources])
err = {'curve': float(np.max(abs(stored['observed'] - y)))}
methods = {'common': [], 'nested_direct': [], 'hindsight_common_bound': []}
for i, src in enumerate(sources):
    same_group = [j for j, other in enumerate(sources) if other.rsplit('_', 1)[0] == src.rsplit('_', 1)[0]]
    others = [j for j in same_group if i != j]
    siblings = [j for j, s in enumerate(sources) if j != i and s.startswith(src.split('_')[0] + '_')]
    errors = []
    for w in [1, 0.75, 0.5, 0.25, 0]:
        accum = []
        for j in siblings:
            inner = [k for k in siblings if k != j]
            same_arm = [k for k in inner if sources[k].split('_')[1] == sources[j].split('_')[1]]
            e = w * y[same_arm].mean(0) + (1 - w) * y[inner].mean(0) - y[j]
            accum.extend((e[a] - e[b]) ** 2 for a, b in itertools.combinations(range(len(doses)), 2))
        errors.append(np.mean(accum))
    w = [1, 0.75, 0.5, 0.25, 0][int(np.argmin(errors))]
    fitted_direct = w * y[others].mean(0) + (1 - w) * y[siblings].mean(0)
    err['nested_direct_refit'] = max(err.get('nested_direct_refit', 0),
                                     float(np.max(abs(fitted_direct - stored['predictions'][i, 1]))))
    forecast = [y[others].mean(0), fitted_direct, y[same_group].mean(0)]
    err['common'] = max(err.get('common', 0), float(np.max(abs(forecast[0] - stored['predictions'][i, 0]))))
    for model, predicted in zip(methods, forecast):
        effects = [(y[i, b] - y[i, a]) - (predicted[b] - predicted[a])
                   for a, b in itertools.combinations(range(len(doses)), 2)]
        regret = y[i, np.argmin(predicted)] - min(y[i])
        methods[model].append((np.mean(np.square(effects)), regret))

summary = json.loads(Path('panel.json').read_text())['summary']
for name, values in methods.items():
    mse, regret = np.mean(values, axis=0)
    err[name + '_contrast_rmse'] = float(abs(np.sqrt(mse) - summary[name]['diff_rmse']))
    err[name + '_regret'] = float(abs(regret - summary[name]['regret']))
assert max(err.values()) < 1e-10
with open('ena.tsv', encoding='utf8') as handle:
    titles = list(csv.DictReader(handle, delimiter='\t'))
mapping = {}
for source in sources:
    line, arm, rep = source.split('_')
    mapping[source] = {stage: sorted({r['sample_accession'] for r in titles
                                      if 'Raw reads: QR_' + line + '_' + arm + rep + '_' + stage + '_ce1' in r['experiment_title']})
                       for stage in ['P1', 'P4']}
parents = {line: sorted(r['experiment_title'].split('Raw reads: ')[-1] for r in titles
                        if 'Raw reads: QR_' + line + '_POT' in r['experiment_title'])
           for line in ['HCTbc', 'SW6bc']}
receipt = {'max_diff': max(err.values()), 'errors': err, 'flask_join': mapping,
           'parent_source_and_technical_aliases': parents,
           'experimental_flasks': len(sources), 'independent_line_backgrounds': 2,
           'dose_contrasts': len(sources) * len(list(itertools.combinations(doses, 2))),
           'unique_best_doses': sorted(set(np.asarray(doses)[np.argmin(y, axis=1)].tolist())),
           'source_sha256': hashlib.sha256(Path('Supp_Figure_7_Source_Data.xlsx').read_bytes()).hexdigest()}
Path('verification.json').write_text(json.dumps(receipt, indent=2))
print(receipt['max_diff'], receipt['dose_contrasts'], receipt['unique_best_doses'])
