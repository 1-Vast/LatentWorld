"""Estimate flask contrast dispersion and a sensitivity range for technical noise."""
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


data = defaultdict(lambda: defaultdict(list))
for sheet in load_workbook('Supp_Figure_7_Source_Data.xlsx', read_only=True, data_only=True):
    for dose, reading, name, *_ in list(sheet.values)[4:]:
        source = re.fullmatch(r'QR_(HCTbc|SW6bc)_(DT|CO)([1-4])_P4_5-Fu', name)
        if source and dose > 0:
            data[source.groups()][dose].append(reading)

report = {}
for line, arm in sorted({k[:2] for k in data}):
    bottles = [data[k] for k in data if k[:2] == (line, arm)]
    entries = []
    for a, b in itertools.combinations(sorted(bottles[0]), 2):
        values = []
        maximum_noise = []
        for bottle in bottles:
            va, vb = np.array(bottle[a]), np.array(bottle[b])
            values.append(np.mean(va) - np.mean(vb))
            sa = np.std(va, ddof=1) / np.sqrt(len(va))
            sb = np.std(vb, ddof=1) / np.sqrt(len(vb))
            maximum_noise.append((sa + sb) ** 2)
        entries.append([np.var(values, ddof=1), np.mean(maximum_noise)])
    raw, noise = np.asarray(entries).T
    report[f'{line}_{arm}'] = {'mean_between_flask_contrast_variance': float(raw.mean()),
                              'mean_worst_correlation_readout_noise_variance': float(noise.mean()),
                              'pairs_above_noise_sensitivity_bound': int(np.sum(raw > noise)), 'pairs': len(raw)}
report['assumptions'] = ('Six readouts per flask/dose are exchangeable and independent within a dose. '
                         'The bound allows arbitrary cross-dose error correlation. Shared plate and normalization '
                         'bias are unmeasured. Four flasks per line and arm; this is a descriptive estimate.')
Path('precision.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
