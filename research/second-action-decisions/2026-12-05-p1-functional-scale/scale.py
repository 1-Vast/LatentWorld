"""P1-func-scale: how much is the population-dispersion channel worth on large panels?

Protocol: PROTOCOL.md (frozen before this run) + amendment A1 recorded in REPORT.md
(the BeatAML `status` field cannot serve as a split: every coverage-filtered sample is
'train/test', so a frozen hash split over patient samples is used instead).

Panels (already on the remote host):
  * BeatAML 2.0 (`beat-auc.tsv`) : population unit = patient sample, 166 inhibitors, y = -auc
  * GDSC        (`gdsc.npz`)     : population unit = cell line,     266 drugs,    y = -ln(IC50)

Functional and rules are the same as the Busch round so the numbers are comparable:
  J(S, d) = min_{i in S} y_i(d)
  R0 mean-only            : m_d
  R1 mixture (two-point)  : (m_d - s_d)(1 - 2^-n) + (m_d + s_d) 2^-n
  R3 permuted dispersion  : R1 with s_d permuted across drugs
  R4 oracle               : argmax of the measured J

Run (remote):
  PYTHONPATH=<deps> python scale.py --gdsc <...>/gdsc.npz --beat <...>/beat-auc.tsv --out scale-results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

SEED = 20261205
N_POP = 2000
SIZES = (3, 5, 10)
COVER = 0.8


def two_point_min(m, s, n):
    return (m - s) * (1.0 - 2.0 ** (-n)) + (m + s) * 2.0 ** (-n)


def coverage_filter(y, covers=(COVER, 0.7, 0.6, 0.5)):
    """Rectangular core: keep drugs covered by >= cover of members, then members covering >= cover of those.

    Coverage level fixed before seeing results (protocol 3): 0.8 first; a lower level is used only when
    0.8 leaves <15 drugs or <20 members, and the level actually used is reported.
    """
    fin = np.isfinite(y)
    rows, cols = np.array([], dtype=int), np.array([], dtype=int)
    for cover in covers:
        cols = np.flatnonzero(fin.mean(axis=0) >= cover)
        rows = np.flatnonzero(fin[:, cols].mean(axis=1) >= cover) if len(cols) else np.array([], dtype=int)
        if len(cols) >= 15 and len(rows) >= 20:
            return rows, cols, float(cover)
    return rows, cols, float(covers[-1])


def evaluate(y, m_d, s_d, pool, s_perm, sizes=SIZES, n_pop=N_POP, rng=None):
    rng = rng or np.random.default_rng(SEED)
    fin = np.isfinite(y)
    out = {}
    for n in sizes:
        if len(pool) < n:
            continue
        dis, keeps, menus = 0, 0, []
        reg = {k: [] for k in ("R0", "R1", "R3", "R4")}
        hits = {k: 0 for k in ("R0", "R1", "R3")}
        for _ in range(n_pop):
            S = rng.choice(pool, size=n, replace=False)
            menu = np.flatnonzero(fin[S].all(axis=0))
            if len(menu) < 10:
                continue
            keeps += 1
            menus.append(int(len(menu)))
            jm = y[np.ix_(S, menu)].min(axis=0)
            p0 = m_d[menu]
            p1 = np.array([two_point_min(m_d[d], s_d[d], n) for d in menu])
            p3 = np.array([two_point_min(m_d[d], s_perm[d], n) for d in menu])
            picks = {"R0": int(np.argmax(p0)), "R1": int(np.argmax(p1)),
                     "R3": int(np.argmax(p3)), "R4": int(np.argmax(jm))}
            dis += int(picks["R0"] != picks["R1"])
            best = float(jm.max())
            for k, j in picks.items():
                reg[k].append(best - float(jm[j]))
                if k != "R4" and picks[k] != picks["R4"]:
                    hits[k] += 1
        row = {"populations": keeps, "disagreement_R0_R1": dis / max(keeps, 1),
               "menu_median": float(np.median(menus)) if menus else None}
        for k, v in reg.items():
            row[k + "_mean_regret"] = float(np.mean(v)) if v else float("nan")
            if k != "R4":
                row[k + "_hit"] = 1.0 - hits[k] / max(keeps, 1)
        d10 = np.subtract(reg["R1"], reg["R0"])
        row["R1_minus_R0"] = {"mean": float(d10.mean()) if keeps else float("nan"),
                              "sd": float(d10.std(ddof=1)) if keeps > 1 else float("nan"),
                              "wins": int((d10 < 0).sum()), "n": int(keeps)}
        d13 = np.subtract(reg["R1"], reg["R3"])
        row["R1_minus_R3"] = {"mean": float(d13.mean()) if keeps else float("nan"),
                              "wins": int((d13 < 0).sum())}
        out[f"n={n}"] = row
    return out


def panel_summary(name, y, train, held, extra):
    rng = np.random.default_rng(SEED + 1)
    m_tr = np.nanmean(y[train], axis=0)
    s_tr = np.nanstd(y[train], axis=0, ddof=1)
    s_tr_perm = s_tr[rng.permutation(len(s_tr))]
    m_all = np.nanmean(y, axis=0)
    s_all = np.nanstd(y, axis=0, ddof=1)
    s_all_perm = s_all[np.random.default_rng(SEED + 2).permutation(len(s_all))]
    sigma_m = float(np.nanstd(m_all, ddof=1))
    res = {"panel": name, "shape": list(y.shape), "n_train": int(len(train)), "n_held": int(len(held)),
           "sigma_m": sigma_m,
           "dispersion_sd_min": float(np.nanmin(s_all)), "dispersion_sd_max": float(np.nanmax(s_all)),
           "dispersion_sd_median": float(np.nanmedian(s_all)),
           "corr_mean_sd": float(np.corrcoef(m_all, s_all)[0, 1])}
    # part A: existence, panel statistics and panel-wide population pool (descriptive)
    partA = evaluate(y, m_all, s_all, np.arange(len(y)), s_all_perm)
    # part B: predictive, statistics from the training members only, populations of held members
    partB = evaluate(y, m_tr, s_tr, held, s_tr_perm) if len(held) >= 5 else {"not_testable": True,
                                                                             "n_held": int(len(held))}
    for tag, block in (("partA_all_panel", partA), ("partB_heldout", partB)):
        res[tag] = block
        for n, row in block.items():
            if not isinstance(row, dict):
                continue
            for k in ("R0_mean_regret", "R1_mean_regret", "R3_mean_regret"):
                if np.isfinite(row.get(k, np.nan)) and sigma_m > 0:
                    row[k.replace("_mean_regret", "_regret_over_sigma")] = row[k] / sigma_m
    res.update(extra)
    return res


def hash_split(ids, frac=0.8):
    def key(s):
        return hashlib.sha256(("p1scale|" + s).encode()).digest()
    order = sorted(range(len(ids)), key=lambda i: key(str(ids[i])))
    cut = int(round(frac * len(ids)))
    return np.array(sorted(order[:cut])), np.array(sorted(order[cut:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gdsc", required=True)
    ap.add_argument("--beat", required=True)
    ap.add_argument("--out", default="scale-results.json")
    ap.add_argument("--dump", default="")
    args = ap.parse_args()
    import pandas as pd

    report = {"seed": SEED, "n_pop": N_POP, "sizes": list(SIZES), "synthetic": False}

    # ---------------- GDSC: aggregated single value per (line, drug)
    z = np.load(args.gdsc, allow_pickle=True)
    y_all = z["y"].astype(float)
    rows, cols, cover = coverage_filter(y_all)
    y = y_all[np.ix_(rows, cols)]
    idx = {int(v): k for k, v in enumerate(rows)}
    tr = np.array([idx[int(i)] for i in z["tr"] if int(i) in idx])
    te = np.array([idx[int(i)] for i in z["te"] if int(i) in idx])
    gdsc_acts = [str(a) for a in z["acts"][cols]]
    report["gdsc"] = panel_summary("GDSC", y, tr, te,
                                   {"filter": {"lines": [int(y_all.shape[0]), int(y.shape[0])],
                                               "drugs": [int(y_all.shape[1]), int(y.shape[1])],
                                               "cover": cover},
                                    "split": {"train": int(len(tr)), "held": int(len(te)),
                                              "source": "archived tr/te arrays"},
                                    "drugs": gdsc_acts,
                                    "m_d": np.nanmean(y[tr], axis=0).tolist(),
                                    "s_d": np.nanstd(y[tr], axis=0, ddof=1).tolist()})

    # robustness: GDSC -ln(IC50) has extrapolated tails; clip to the plausible assayed band
    # (IC50 between exp(-4)=0.018 and exp(4)=55 uM) and repeat. Not a preregistered test:
    # a data-quality control recorded as such in the report.
    y_clip = np.clip(y, -4.0, 4.0)
    report["gdsc_clipped"] = panel_summary("GDSC_clipped", y_clip, tr, te,
                                           {"filter": {"clip": [-4.0, 4.0], "lines": int(y.shape[0]),
                                                       "drugs": int(y.shape[1])},
                                            "split": {"train": int(len(tr)), "held": int(len(te)),
                                                      "source": "archived tr/te arrays"},
                                            "drugs": gdsc_acts,
                                            "m_d": np.nanmean(y_clip[tr], axis=0).tolist(),
                                            "s_d": np.nanstd(y_clip[tr], axis=0, ddof=1).tolist()})

    # ---------------- BeatAML: population unit = patient sample, y = -auc
    d = pd.read_csv(args.beat, sep="\t", low_memory=False)
    d = d[d.dbgap_rnaseq_sample.notna()].copy()
    d["dbgap_rnaseq_sample"] = d.dbgap_rnaseq_sample.astype(str)
    d = d[d.dbgap_rnaseq_sample.str.len() > 0]
    d["y"] = -d["auc"].astype(float)
    piv = d.pivot_table(index="dbgap_rnaseq_sample", columns="inhibitor", values="y", aggfunc="mean")
    yb_all = piv.to_numpy(float)
    rb, cb, cover_b = coverage_filter(yb_all)
    yb = yb_all[np.ix_(rb, cb)]
    samples = np.array(piv.index)[rb]
    trb, teb = hash_split(samples)
    report["beataml"] = panel_summary("BeatAML", yb, trb, teb,
                                      {"filter": {"samples": [int(yb_all.shape[0]), int(yb.shape[0])],
                                                  "drugs": [int(yb_all.shape[1]), int(yb.shape[1])],
                                                  "cover": cover_b},
                                       "split": {"train": int(len(trb)), "held": int(len(teb)),
                                                 "source": "frozen hash split over patient samples (amendment A1)"},
                                       "status_counts": {k: int(v) for k, v in
                                                         d.groupby("status").size().items()},
                                       "drugs": [str(c) for c in piv.columns[cb]],
                                       "m_d": np.nanmean(yb[trb], axis=0).tolist(),
                                       "s_d": np.nanstd(yb[trb], axis=0, ddof=1).tolist()})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    brief = {k: {kk: v.get(kk) for kk in ("shape", "filter", "sigma_m", "n_train", "n_held")}
             for k, v in report.items() if isinstance(v, dict) and "panel" in v}
    print(json.dumps(brief, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
