"""Control C2: sensitivity of the GDSC population-channel result to the assay-band restriction.

Control C1 (in scale.py) restricted the archived -ln(IC50) to +-4 log units (IC50 in
[0.018, 55] uM) and the dispersion effect vanished. This script sweeps the band so the
conclusion does not rest on one arbitrary cut. It is a data-quality sensitivity analysis,
not a preregistered test.

Run (remote):
  PYTHONPATH=<deps> python bands.py --gdsc <...>/gdsc.npz --out bands.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from scale import coverage_filter, evaluate, two_point_min  # noqa: F401

BANDS = (2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, None)  # None = no restriction (archived matrix)
# --mode nan: out-of-band fits are treated as UNMEASURED (NaN) instead of clipped, so the
# response is never compressed; this is the cleaner control for "the effect lives in
# extrapolated IC50s".


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gdsc", required=True)
    ap.add_argument("--out", default="bands.json")
    ap.add_argument("--mode", choices=("clip", "nan"), default="clip")
    args = ap.parse_args()
    z = np.load(args.gdsc, allow_pickle=True)
    y_all = z["y"].astype(float)
    rows, cols, cover = coverage_filter(y_all)
    idx = {int(v): k for k, v in enumerate(rows)}
    tr = np.array([idx[int(i)] for i in z["tr"] if int(i) in idx])
    te = np.array([idx[int(i)] for i in z["te"] if int(i) in idx])
    out = {"cover": cover, "bands": {}}
    for band in BANDS:
        y = y_all[np.ix_(rows, cols)].copy()
        if band is not None:
            if args.mode == "clip":
                y = np.clip(y, -band, band)
            else:
                y[np.abs(y) > band] = np.nan
        m_tr = np.nanmean(y[tr], axis=0)
        s_tr = np.nanstd(y[tr], axis=0, ddof=1)
        perm = s_tr[np.random.default_rng(20261206).permutation(len(s_tr))]
        ev = evaluate(y, m_tr, s_tr, te, perm, sizes=(3, 5, 10))
        row = {}
        for n, r in ev.items():
            row[n] = {"disagreement": r["disagreement_R0_R1"], "R0": r["R0_mean_regret"],
                      "R1": r["R1_mean_regret"], "R3": r["R3_mean_regret"],
                      "hit_R0": r["R0_hit"], "hit_R1": r["R1_hit"],
                      "R1_minus_R0": r["R1_minus_R0"]["mean"], "wins": r["R1_minus_R0"]["wins"]}
        row["dispersion_median"] = float(np.median(s_tr))
        row["sigma_m"] = float(np.std(np.nanmean(y, axis=0), ddof=1))
        base = y_all[np.ix_(rows, cols)]
        row["out_of_band_fraction"] = float((np.abs(base[np.isfinite(base)]) > band).mean()) if band else 0.0
        row["finite_fraction"] = float(np.isfinite(y).mean())
        out["bands"][str(band)] = row
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out["bands"], indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
