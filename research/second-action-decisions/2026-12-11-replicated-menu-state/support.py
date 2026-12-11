"""Audit actual same-menu reversals with each physical well kept separate."""

from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from openpyxl import load_workbook

from composition import CALIBRATION, TIMES, schedules


MENUS = ([8, 9, 10], [14, 17], [15, 18], [16, 19])
METRICS = ("total", "area", "resistant")


def raw_workbook(path, line):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book.worksheets[0]
        def read_block(base):
            rows = list(sheet.iter_rows(min_row=base, max_row=base+8, max_col=391, values_only=True))
            assert [int(str(row[0])[1:]) for row in rows] == TIMES.tolist()
            return np.array([row[1:] for row in rows], float).reshape(9, 26, 5, 3)[:, :, 1:4]
        area, sensitive, resistant = (read_block(base) for base in (6, 20, 35))
    finally:
        book.close()
    raw = np.stack([sensitive, resistant], axis=-1)
    valid = (raw > 0).all(-1)&(area > 0)
    gain, offset = map(np.array, CALIBRATION[line])
    mass = np.where(valid[..., None], raw, np.nan)**gain * 10**offset
    return mass, np.where(valid, area, np.nan)


def menu_options(excluded):
    plan = schedules()
    for menu in MENUS:
        assert np.all(plan[menu, :2] == plan[menu[0], :2])
        assert np.all(plan[menu, 2] == plan[menu, 3])
        if not set(menu) & excluded:
            yield menu


def read_panel(root):
    archive = json.loads((root/"unique-scores.json").read_text())
    data = {}
    for name in CALIBRATION:
        path = root/"authors/Validation/_Excel"/f"{name}_master_fluorescence_results.xlsx"
        mass, area = raw_workbook(path, name)
        exclude = {i-1 for i in archive[name]["excluded_one_based"]}
        data[name] = (mass, area, list(menu_options(exclude)), hashlib.sha256(path.read_bytes()).hexdigest())
    return data


def outcomes(count, area):
    values = np.stack([count.sum(-1), area, count[..., 1]], axis=-1)
    return np.log(values[-1]/values[4])


def certificate(panel):
    report = {}
    for name, (mass, area, menus, source) in panel.items():
        y = outcomes(mass, area)
        details = {m: [] for m in METRICS}
        for menu in menus:
            for a, b in combinations(menu, 2):
                for i, m in enumerate(METRICS):
                    levels = []
                    for mix in range(3):
                        c, d = y[a, mix, :, i], y[b, mix, :, i]
                        c, d = c[np.isfinite(c)], d[np.isfinite(d)]
                        if min(len(c), len(d)) < 2:
                            continue
                        raw = c[:, None]-d[None]
                        low, high = float(raw.min()), float(raw.max())
                        avg = float(raw.mean())
                        levels.append(dict(mix=mix, arm_wells=[len(c), len(d)], mean=avg,
                                           low=low, high=high, stable=int(low > 0)-int(high < 0)))
                    for one, two in combinations(levels, 2):
                        details[m].append(dict(menu=menu[0], pair=[a,b], low_mix=one, high_mix=two,
                                               point_flip=one["mean"]*two["mean"] < 0,
                                               strict_flip=one["stable"]*two["stable"] == -1))
        report[name] = dict(total_menus=len(menus), source_sha256=source, details=details,
                            reversal_counts={m: dict(eligible=len(x), point=sum(t["point_flip"] for t in x),
                                                     strict=sum(t["strict_flip"] for t in x)) for m,x in details.items()})
    return report


if __name__ == "__main__":
    print(json.dumps(certificate(read_panel(Path(sys.argv[1]))), indent=2, allow_nan=False))
