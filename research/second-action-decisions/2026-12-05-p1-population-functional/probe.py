"""P1-func diagnostic: why is the population-functional channel negligible on this menu?

Emits the derived per-drug statistics (small table) so the report can show the
mean/dispersion structure without re-reading the raw screen. No new hypothesis test;
this is bookkeeping for the negative result in REPORT.md.

Run (remote):
  PYTHONPATH=<deps> python probe.py --rds <...>/follow.rds --out menu-stats.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiment import frozen_split, load_busch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rds", required=True)
    ap.add_argument("--out", default="menu-stats.json")
    args = ap.parse_args()
    cube = load_busch(args.rds)
    train, held = frozen_split(cube["ids"], cube["protocol"])
    val = cube["area"].mean(axis=2)
    m_d = val[train].mean(axis=0)
    s_d = val[train].std(axis=0, ddof=1)
    out = {
        "clones": cube["ids"], "protocol": cube["protocol"].tolist(),
        "drugs": cube["acts"],
        "value_area": val.tolist(),
        "train_mean": m_d.tolist(), "train_sd": s_d.tolist(),
        "train": [cube["ids"][i] for i in train], "held": [cube["ids"][i] for i in held],
        "corr_mean_sd": float(np.corrcoef(m_d, s_d)[0, 1]),
        "spearman_mean_sd": float(np.corrcoef(np.argsort(np.argsort(m_d)),
                                              np.argsort(np.argsort(s_d)))[0, 1]),
        "rank_mean_top5": [cube["acts"][i] for i in np.argsort(-m_d)[:5]],
        "rank_low_dispersion_top5": [cube["acts"][i] for i in np.argsort(s_d)[:5]],
        "mean_range": [float(m_d.min()), float(m_d.max())],
        "sd_range": [float(s_d.min()), float(s_d.max())],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("corr_mean_sd", "spearman_mean_sd", "rank_mean_top5",
                                         "rank_low_dispersion_top5", "mean_range", "sd_range")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
