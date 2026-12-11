"""Check deep-fork labels directly in instrument XML and replay the analytic arm contrast."""
import argparse
from datetime import datetime, timedelta
import json
from math import exp, expm1
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np


# First-dose calendar times and minutes observed in condition sheets and instrument notes.
DESIGN = {
    'GH1915': ('MCF7', '2019-05-22 13:10', 75, [0, 4320, 8650, 12965, 17290],
               [1440, 5760, 10090, 14405, 18730]),
    'GH2003': ('MDA-MB-231', '2020-01-28 13:45', 200, [0, 4215, 8605, 12945, 17695],
               [1450, 5655, 10055, 14385, 19135]),
}
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def read_counts(path, origin):
    with ZipFile(path) as z:
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for item in ET.fromstring(z.read('xl/sharedStrings.xml')):
                strings.append(''.join(t.text or '' for t in item.iter(NS + 't')))
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    epoch = datetime(1899, 12, 30)
    columns, series = {}, {}
    for row in sheet.iter(NS + 'row'):
        data = {}
        for cell in row.findall(NS + 'c'):
            typ = cell.get('t')
            value = cell.findtext(NS + 'v')
            if typ == 's':
                value = strings[int(value)]
            elif typ == 'inlineStr':
                value = ''.join(t.text or '' for t in cell.iter(NS + 't'))
            data[re.match(r'[A-Z]+', cell.get('r'))[0]] = value
        if not columns:
            if data.get('B') == 'Elapsed':
                for column, label in data.items():
                    m = re.fullmatch(r'([345]) Treat\s*\(([A-H]\d+)\)', label or '')
                    if m:
                        well, n = m[2], int(m[1])
                        assert int(well[1:]) in (12 - 2 * n, 13 - 2 * n)
                        columns[column] = well
                        series[well] = (n, [], [])
            continue
        if not data.get('A') or not data.get('B'):
            continue
        timestamp = epoch + timedelta(seconds=round(float(data['A']) * 86400))
        t = (timestamp - origin).total_seconds() / 3600
        for column, well in columns.items():
            if data.get(column) is not None:
                v = float(data[column])
                if np.isfinite(v):
                    series[well][1].append(t)
                    series[well][2].append(v)
    assert len(series) == 36 and all(len(t) > 5 for _, t, _ in series.values())
    return {w: (n, np.array(t), np.array(c)) for w, (n, t, c) in series.items()}


def expected_branch(plate, k, end, model, name, lines):
    line, _, nm, on, off = DESIGN[plate]
    u, up, down = nm / 100, *model['config']
    on, off = np.array(on) / 60, np.array(off) / 60
    beta = np.array(model['coef']).reshape(len(lines) + 1, -1)
    b = beta[0] + beta[1 + lines.index(line)]
    r, last = 0., 0.
    for start, finish in zip(on[:k], off[:k]):
        r *= exp(-(start - last) / down)
        r = u + (r - u) * exp(-(finish - start) / up)
        last = finish
    decision = on[k]
    r *= exp(-(decision - last) / down)
    pulse, recovery = off[k] - decision, end - off[k]
    assert recovery > 0

    def contrast(initial):
        during = u * pulse + (initial - u) * (-up * expm1(-pulse / up))
        at_wash = u + (initial - u) * exp(-pulse / up)
        after = at_wash * (-down * expm1(-recovery / down))
        stop_integral = initial * (-down * expm1(-(pulse + recovery) / down))
        value = b[3] * u * pulse
        if name != 'memoryless':
            value += b[4] * (during + after - stop_integral)
        if name == 'feedback':
            value += b[5] * u * during
        return value / 24

    return contrast(r), contrast(0.)


def check(source, panels, run):
    results = json.loads((run / 'summary.json').read_text(encoding='utf8'))
    predictions = json.loads((run / 'predictions.json').read_text(encoding='utf8'))
    n_counts, n_queries, max_count, max_time, max_formula = 0, 0, 0., 0., 0.
    outcome_diff = 0.
    menus = []
    with np.load(panels / 'howard_trajectories.npz', allow_pickle=False) as f:
        for plate, (line, when, nm, on, off) in DESIGN.items():
            original = read_counts(source / 'Raw Data' / f'{line}_Serial_Treatment.xlsx',
                                   datetime.fromisoformat(when))
            ids = np.flatnonzero(f['plate'] == plate)
            assert set(original) == set(f['well'][ids])
            for j in ids:
                well = str(f['well'][j])
                n, clock, raw = original[well]
                a, b = f['offset'][j:j + 2]
                assert f['n_pulses'][j] == n and f['split'][j] == 'test' and f['dose_nm'][j] == nm
                np.testing.assert_allclose(f['on_h'][j, :n], np.array(on[:n]) / 60, atol=1e-10, rtol=0)
                np.testing.assert_allclose(f['off_h'][j, :n], np.array(off[:n]) / 60, atol=1e-10, rtol=0)
                max_time = max(max_time, float(np.max(abs(clock - f['time_h'][a:b]))))
                max_count = max(max_count, float(np.max(abs(raw - f['count'][a:b]))))
                n_counts += len(clock)
            for item in [m for m in results['menus'] if m['plate'] == plate]:
                k = item['history_pulses']
                decision = on[k] / 60
                assert abs(item['cut_h'] - decision) < 1e-10
                arm = [[], []]
                windows = set()
                for rec in [r for r in predictions if r['menu'] == f'{plate}/{k + 1}']:
                    n, t, c = original[rec['well']]
                    assert n - k == rec['act']
                    s = np.flatnonzero(t < decision)[-1]
                    e = np.argmin(abs(t - decision - 48))
                    p = np.flatnonzero(t >= t[s] - 24)[0]
                    np.testing.assert_allclose([rec['actual_cut_h'], rec['past_h'], rec['target_h']],
                                               [t[s], t[p], t[e]], atol=1e-10, rtol=0)
                    assert t[p] >= off[k - 1] / 60 and t[s] < decision
                    windows.add((t[s] - t[p], decision - t[s], t[e] - decision))
                    observed = np.log1p(c[e]) - np.log1p(c[s])
                    arm[n - k].append(observed)
                    outcome_diff = max(outcome_diff, abs(float(observed) - rec['observed']))
                    n_queries += 1
                assert len(arm[0]) == len(arm[1]) == 12 and len(windows) == 1
                diff = float(np.mean(arm[1]) - np.mean(arm[0]))
                outcome_diff = max(outcome_diff, abs(diff - item['observed']))
                lookback, pre, post = windows.pop()
                for name in ('memoryless', 'linear', 'mode', 'feedback'):
                    full, skip = expected_branch(plate, k, decision + post, results['models'][name], name,
                                                 results['lines'])
                    max_formula = max(max_formula, abs(full - item['scores'][name]['branch']),
                                      abs(skip - item['scores'][name + '_skip']['branch']))
                menus.append(dict(plate=plate, history_pulses=k, observation_lookback_h=lookback,
                                  pre_image_lead_h=pre, endpoint_after_dose_h=post,
                                  raw_redose_minus_stop=diff))
    assert len(menus) == 4 and n_queries == 96
    assert max_time < 1e-10 and max_count < 1e-10 and outcome_diff < 1e-10 and max_formula < 1e-10
    return dict(plates=2, physical_wells=72, raw_counts=n_counts, factual_queries=n_queries, menus=menus,
                maximum_time_difference_h=max_time, maximum_raw_count_difference=max_count,
                maximum_factual_or_branch_score_difference=outcome_diff,
                maximum_analytic_branch_difference=max_formula)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'panels', 'run', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    checked = check(args.source, args.panels, args.run)
    args.out.write_text(json.dumps(checked, indent=2) + '\n', encoding='utf8')
    print(json.dumps(checked, indent=2))
