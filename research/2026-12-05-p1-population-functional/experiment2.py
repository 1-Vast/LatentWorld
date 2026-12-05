"""P1-func, amendment 1: a graded population functional (worst-clone margin).

Why the amendment: the frozen protocol's functional P(all |S| clones respond) saturates
on this menu (tau is the pool median, so per-clone response probabilities are ~0 or ~1),
and its replicate noise floor (0.224) is five times the measured regret gap (0.046).
Per PROTOCOL section 5.4 that functional is recorded as NOT TESTABLE here, not as
"mechanism absent". This script therefore tests the same hypothesis on a graded,
non-saturating population functional that was not used to make any earlier decision:

    J(S, d) = min_{i in S} value_i(d)        ("the worst clone in the population")
    R0 mean-only prediction:      m_d
    R1 mixture prediction:        (m_d - s_d)(1 - 2^-n) + (m_d + s_d) 2^-n
    R3 destructive control:       same as R1 with the s_d vector permuted across drugs
    R4 oracle:                    argmax of the measured J
    R2 same-information direct:   argmax m_d  (identical to R0 under a monotone rule)

The regret is measured in toxicity points (percentage points of the dose-averaged
response). Everything else (data, split, units, leakage checks) is identical to the
frozen run; the split is the same frozen hash split.

Run (remote):
  PYTHONPATH=<deps> python experiment2.py --rds <...>/follow.rds --out results-amendment1.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from experiment import frozen_split, load_busch, paired_stats

QS = (2, 3, 5)


def two_point_min(m, s, n):
    """E[min of n i.i.d. draws from the two-point 50/50 lattice with mean m, SD s]."""
    return (m - s) * (1.0 - 2.0 ** (-n)) + (m + s) * 2.0 ** (-n)


def analyse(cube):
    out = {"shapes": {"area": list(cube["area"].shape)}, "clone_ids": cube["ids"],
           "protocol": cube["protocol"].tolist(), "n_drugs": len(cube["acts"])}
    train, held = frozen_split(cube["ids"], cube["protocol"])
    out["split"] = {"train": [cube["ids"][i] for i in train], "held": [cube["ids"][i] for i in held]}
    out["leak_check"] = {"train_held_overlap": int(len(set(train) & set(held)))}

    import itertools
    for endpoint in ("area", "y"):
        val3 = cube["area"] if endpoint == "area" else cube["y"]
        val = val3.mean(axis=2)
        r1, r2 = val3[:, :, 0], val3[:, :, 1]
        tech_sd = float(np.sqrt(np.mean((r1 - r2) ** 2) / 2.0))
        res = {"technical_sd": tech_sd,
               "between_clone_sd_mean": float(val.std(axis=0, ddof=1).mean())}
        res["between_over_technical"] = res["between_clone_sd_mean"] / tech_sd

        m_d = val[train].mean(axis=0)
        s_d = val[train].std(axis=0, ddof=1)
        rng = np.random.default_rng(20261205)
        s_perm = s_d[rng.permutation(len(s_d))]
        res["dispersion_spread"] = {"min": float(s_d.min()), "max": float(s_d.max()),
                                    "mean": float(s_d.mean())}

        # ------------------------------------------------ Part A: existence, all clones
        subs = [tuple(int(i) for i in c) for c in itertools.combinations(range(len(val)), 3)]
        disA, reg = 0, {"mean_only": [], "mixture": []}
        for S in subs:
            jm = np.array([val[list(S), d].min() for d in range(val.shape[1])])
            m_s = np.array([val[list(S), d].mean() for d in range(val.shape[1])])
            s_s = np.array([val[list(S), d].std(ddof=1) for d in range(val.shape[1])])
            a0 = int(np.argmax(m_s))
            a1 = int(np.argmax([two_point_min(m_s[d], s_s[d], len(S)) for d in range(val.shape[1])]))
            disA += int(a0 != a1)
            reg["mean_only"].append(float(jm.max() - jm[a0]))
            reg["mixture"].append(float(jm.max() - jm[a1]))
        res["partA_existence"] = {
            "subsets": len(subs), "disagreement_rate": disA / len(subs),
            "regret_mean_only": float(np.mean(reg["mean_only"])),
            "regret_mixture_oracle_stats": float(np.mean(reg["mixture"])),
            "ceiling_mean_only": float(np.mean(reg["mean_only"])),
        }

        # -------------------------------------------- Part B: predictive, held-out clones
        rows = {}
        for n in QS:
            subsets = [tuple(int(i) for i in c) for c in itertools.combinations(held, n)]
            acc = {k: [] for k in ("R0_mean_only", "R1_mixture", "R3_permuted", "R4_oracle")}
            hits = {k: 0 for k in ("R0_mean_only", "R1_mixture", "R3_permuted")}
            floor = []
            for S in subsets:
                idx = list(S)
                jm = np.array([val[idx, d].min() for d in range(val.shape[1])])
                pred0 = m_d
                pred1 = np.array([two_point_min(m_d[d], s_d[d], n) for d in range(val.shape[1])])
                pred3 = np.array([two_point_min(m_d[d], s_perm[d], n) for d in range(val.shape[1])])
                picks = {"R0_mean_only": int(np.argmax(pred0)), "R1_mixture": int(np.argmax(pred1)),
                         "R3_permuted": int(np.argmax(pred3)), "R4_oracle": int(np.argmax(jm))}
                best = float(jm.max())
                for k, d in picks.items():
                    acc[k].append(best - float(jm[d]))
                    if k != "R4_oracle" and picks[k] != picks["R4_oracle"]:
                        hits[k] += 1
                # replicate-level functional noise floor for this subset
                j1 = np.array([r1[idx, d].min() for d in range(val.shape[1])])
                j2 = np.array([r2[idx, d].min() for d in range(val.shape[1])])
                floor.extend(np.abs(j1 - j2).tolist())
            row = {"subsets": len(subsets)}
            for k, v in acc.items():
                row[k] = {"mean_regret": float(np.mean(v)),
                          "hit_rate": 1.0 if k == "R4_oracle" else 1.0 - hits[k] / len(subsets)}
            row["ceiling_over_mean_only"] = float(np.mean(acc["R0_mean_only"]))
            row["functional_replicate_noise"] = {"mean_abs": float(np.mean(floor)),
                                                 "sd": float(np.std(floor))}
            row["paired_R1_minus_R0"] = paired_stats(np.subtract(acc["R1_mixture"], acc["R0_mean_only"]))
            row["paired_R1_minus_R3"] = paired_stats(np.subtract(acc["R1_mixture"], acc["R3_permuted"]))
            rows[f"n={n}"] = row
        res["partB_heldout"] = rows
        # rank agreement between the mean ordering and the measured worst-clone ordering
        measured = np.array([val[held, d].min() for d in range(val.shape[1])])
        order_mean = np.argsort(-m_d)
        order_meas = np.argsort(-measured)
        res["rank_top5_overlap"] = len(set(order_mean[:5].tolist()) & set(order_meas[:5].tolist()))
        out[endpoint] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rds", required=True)
    ap.add_argument("--out", default="results-amendment1.json")
    args = ap.parse_args()
    cube = load_busch(args.rds)
    res = analyse(cube)
    res["synthetic"] = False
    res["amendment"] = "graded worst-clone functional; frozen protocol's saturated functional recorded as not testable"
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("split", "leak_check")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
