"""Check reproducibility of true history-by-action contrasts across disjoint wells."""

import argparse
import json
from pathlib import Path

import numpy as np
import openpyxl

from composition import CALIBRATION, TIMES


def load(author, name, prior):
    w = openpyxl.load_workbook(author / (name + "_master_fluorescence_results.xlsx"), read_only=True, data_only=True)
    tab = w.worksheets[0]

    def block(start):
        rows = list(tab.iter_rows(min_row=start, max_row=start+8, max_col=391, values_only=True))
        assert [int(str(row[0])[1:]) for row in rows] == list(TIMES)
        return np.asarray([row[1:] for row in rows], dtype=float).reshape(9,26,5,3)[:, :, 1:4]

    area, sens, resist = (block(start) for start in (6, 20, 35))
    w.close()
    raw = np.stack((sens, resist), axis=-1)
    slope, shift = map(np.asarray, CALIBRATION[name])
    valid = (raw > 0).all(-1) & (area > 0)
    counts = np.full_like(raw, np.nan)
    counts[valid] = 10**shift * raw[valid]**slope
    area[~valid] = np.nan
    for key, reconstructed in (("counts", np.nanmean(counts, axis=3)), ("area", np.nanmean(area, axis=3))):
        np.testing.assert_allclose(reconstructed, prior[name+"."+key], atol=1e-12, rtol=1e-12, equal_nan=True)
    return np.concatenate((counts.sum(-1, keepdims=True), counts, area[..., None]), axis=-1)


def stats(values):
    sign = np.array([1.,-1.,-1.,1.])
    delta = sign @ np.stack([a.mean(0) for a in values])
    noise = sum(np.var(a, axis=0, ddof=1)/len(a) for a in values)
    single = delta**2 + sum(np.var(a, axis=0) for a in values)
    return dict(observed_dd=delta.tolist(), cross=(delta**2-noise).tolist(), single_ms=single.tolist())


def analyze(f, cases):
    results = []
    for entry in cases:
        rows, mixes = entry["routes"], entry["mixes"]
        arms = [f[[0,4,-1], r, m] for pair, m in zip(rows, mixes) for r in pair]
        valid = [np.isfinite(a).all(axis=(0,2)) for a in arms]
        amount = [int(z.sum()) for z in valid]
        if min(amount) < 2:
            continue
        values = [np.log(arm[:, ok]) for arm, ok in zip(arms,valid)]
        for i, stage in enumerate(("before","after")):
            scored = [v[i+1]-v[i] for v in values]
            result = stats(scored)
            results.append(dict(system=entry["system"], scope=entry["scope"], dose=entry["dose"],
                                routes=rows, mixes=mixes, wells_per_arm=amount, stage=stage, **result))
    return results


def aggregate(rows):
    report = {}
    axes = ("total","sensitive","resistant","area")
    for k in sorted({(r["system"], r["scope"], r["stage"]) for r in rows}):
        items = [r for r in rows if (r["system"],r["scope"],r["stage"]) == k]
        cross = np.mean([r["cross"] for r in items], axis=0)
        ms = np.mean([r["single_ms"] for r in items], axis=0)
        observed = np.sqrt(np.mean([np.square(r["observed_dd"]) for r in items], axis=0))
        report["/".join(k)] = dict(cases=len(items), channels={
            a:dict(cross=float(x), single_ms=float(s), repeat_fraction=float(x/s), observed_rms=float(o))
            for a,x,s,o in zip(axes,cross,ms,observed)})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("author","prior","scores","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args = p.parse_args()
    original = json.loads(args.scores.read_text())
    evidence = []
    with np.load(args.prior, allow_pickle=False) as prior:
        for name in CALIBRATION:
            data = load(args.author,name,prior)
            evidence.extend(analyze(data,[r for r in original["cases"] if r["system"] == name]))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"details.json").write_text(json.dumps(evidence,allow_nan=False)+"\n",encoding="utf8")
    (args.out/"summary.json").write_text(json.dumps(aggregate(evidence),indent=2,allow_nan=False)+"\n",encoding="utf8")
