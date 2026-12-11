"""Independently check workbook origins, repeated raw observations and action scores."""
from itertools import combinations
from pathlib import Path
import hashlib
import json

import numpy as np
import openpyxl

from composition import CALIBRATION, read, schedules


def load_raw(path):
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    values = list(book.worksheets[0].iter_rows(max_row=43, max_col=391, values_only=True))
    book.close()
    blocks = [np.array([v[1:] for v in values[row:row+9]], float).T for row in (5, 19, 34)]
    return np.stack(blocks, 1).reshape(26, 5, 3, 3, 9)


def run():
    src = Path("authors/Validation/_Excel")
    raw, records = {}, {}
    archive = np.load("memory-predictions.npz")
    scores = json.loads(Path("memory-scores.json").read_text())
    differences = []
    for name, (scale, offset) in CALIBRATION.items():
        path = src / (name + "_master_fluorescence_results.xlsx")
        v = load_raw(path)
        raw[name] = v
        counts = (10. ** np.array(offset)[:, None]) * v[..., 1:, :] ** np.array(scale)[:, None]
        # Each fluorescent channel and the geometric area must have a usable image.
        mask = np.all(v[:, 1:4] > 0, axis=3)
        count_mean = np.nanmean(np.where(mask[..., None, :], counts[:, 1:4], np.nan), axis=2)
        count_helper, _, n = read(src, name)
        diff = np.nanmax(abs(count_mean.transpose(3, 0, 1, 2) - count_helper))
        assert diff < 1e-8
        true = np.log(count_mean.sum(2)[..., -1] / count_mean.sum(2)[..., 0])
        low = [8, 9, 10, 20, 21, 22]
        consistent = []
        ratio = counts[:, 1:4].sum(3)
        indiv = np.where(mask[..., 0] & mask[..., -1], np.log(np.maximum(ratio[..., -1], 1) / np.maximum(ratio[..., 0], 1)), np.nan)
        for row in low:
            for mix in range(3):
                # All cross-arm differences use different wells. Intervals here measure
                # separation among measured cultures, not technical FDR or causal pairing.
                diffs = (indiv[row,mix,:,None] - indiv[row+3,mix,None,:]).ravel()
                diffs = diffs[np.isfinite(diffs)]
                consistent.append(bool(len(diffs) and (np.all(diffs>0) or np.all(diffs<0))))
        for method, expected in scores[name].items():
            pred = np.log(archive[name+"."+method].sum(2))
            cost = []
            for i in low:
                for k in range(3):
                    y = true[[i,i+3],k]
                    z = pred[[i,i+3],k]
                    if np.isfinite(y).all() and np.isfinite(z).all():
                        win = z <= z.min() + 1e-10
                        cost.append(np.mean(y[win]) - min(y))
            differences.append(abs(np.mean(cost)-expected["count_order"]["regret"]))
        records[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             included_wells_D28=int(n[-1,8:].sum()),
                             separated_order_comparisons=sum(consistent),
                             max_count_diff=float(diff))
    duplicates = {}
    for x, y in combinations(raw, 2):
        a, b = raw[x], raw[y]
        for j, chan in enumerate(["area","sensitive","resistant"]):
            va, vb = a[:,1:4,:,j].reshape(-1,9), b[:,1:4,:,j].reshape(-1,9)
            same = (va==vb) & (va>0)
            keys = {tuple(row) for row in va if np.all(row>0)}
            match = [row for row in vb if np.all(row>0) and tuple(row) in keys]
            duplicates[x+"/"+y+"/"+chan] = dict(matched_values=int(same.sum()),
                matched_traces=int((same.all(1)).sum()), any_position_traces=len(match))
    # Check dose, first-action grouping and equal prior exposure in the source that
    # gives numerical week-by-week schedules. Other systems use the same named templates.
    book = openpyxl.load_workbook(src/"MCF7_DoxoR_master_fluorescence_results.xlsx",read_only=True,data_only=True)
    rows = list(book.worksheets[1].iter_rows(min_row=4,max_row=29,max_col=11,values_only=True))
    encoded = [[(r[2+j],r[7+j]) for j in range(4)] for r in rows]
    constant = [r[0] for r in encoded[:8]]
    assert np.array_equal(np.array([[constant.index(w) for w in r] for r in encoded]), schedules())
    max_delta = max(differences)
    assert max_delta < 1e-9
    Path("audit.json").write_text(json.dumps(dict(sources=records,cross_sheet_duplicates=duplicates,
       independent_menu_recomputations=len(differences),max_regret_difference=max_delta,
       source_verified_weekly_schedules=len(encoded)),indent=2))


if __name__ == "__main__":
    run()
