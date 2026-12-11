"""P1-func: is the population-level (nonlinear) functional channel real and estimable?

Protocol: PROTOCOL.md (frozen before this run). Data: Busch follow-up screen
(`follow.rds`), read-only on the remote host.

Units are CLONES (13). The two technical replicates are averaged for every decision
and are used only to estimate the noise floor. Held-out clones follow the frozen
hash split of the previous round, so results are comparable with it.

Run (remote):
  PYTHONPATH=<deps> python experiment.py --rds <path>/follow.rds --out results.json
Local smoke test (synthetic, must never be mixed into results.json):
  python experiment.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math

import numpy as np

CLONES_HELD_BY_GROUP = (("Vemurafenib", 3), ("DabTram", 2))


# ----------------------------------------------------------------------------- data
def load_busch(path):
    import pyreadr

    frame = pyreadr.read_r(str(path))[None].copy()
    frame["Dose"] = np.asarray(frame["Dose"], dtype=float)
    groups = frame[["CellLine", "Treatment"]].drop_duplicates().set_index("CellLine")["Treatment"].to_dict()
    ids = sorted(set(groups) - {"Parental"})
    acts = sorted(frame["Name"].unique())

    def cube(table):
        return np.stack([table[table.CellLine == u]
                         .pivot(index="Name", columns="Replicate", values="Toxicity")
                         .loc[acts, ["1", "2"]].to_numpy(float) for u in ids])

    focus = frame[np.abs(frame["Dose"] - 0.1) <= 1e-3]
    y = cube(focus)                                                   # (clone, drug, rep)
    means = frame.groupby(["Name", "CellLine", "Replicate"], as_index=False)["Toxicity"].mean()
    area = cube(means)
    assert y.shape == (13, 20, 2) and area.shape == (13, 20, 2)
    assert np.isfinite(y).all() and np.isfinite(area).all()
    return dict(ids=ids, acts=acts, protocol=np.array([groups[u] for u in ids]), y=y, area=area)


def frozen_split(ids, protocol):
    order = lambda i: hashlib.sha256(("midpoint100|" + ids[i]).encode()).digest()
    held = []
    for name, n in CLONES_HELD_BY_GROUP:
        candidates = np.flatnonzero(protocol == name)
        held.extend(sorted(candidates, key=order)[:n])
    held = np.array(sorted(held))
    return np.setdiff1d(np.arange(len(ids)), held), held


# ------------------------------------------------------------------------ statistics
def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def phi_vec(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(z) / math.sqrt(2.0)))


def two_point(m, s):
    """Two-point lattice with mean m, SD s (50/50)."""
    return np.array([m - s, m + s]), np.array([0.5, 0.5])


def respond_prob(values, weights, tau, sd):
    """P(response) for a mixture over values, each with technical noise sd."""
    return float(sum(w * (1.0 - phi((tau - v) / sd)) for v, w in zip(values, weights)))


def tail_prob(p, n, q):
    """P(at least ceil(q n) responders out of n i.i.d. Bernoulli(p))."""
    need = int(math.ceil(q * n))
    return float(sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(need, n + 1)))


def paired_stats(diff):
    d = np.asarray(diff, float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    t = mean / (sd / math.sqrt(n)) if sd > 0 else float("inf") if mean else 0.0
    p_norm = 2 * (1 - phi(abs(t))) if np.isfinite(t) else 0.0
    wins = int((d < 0).sum())  # negative = first rule has smaller regret
    ties = int((d == 0).sum())
    k = wins
    p_sign = 2 * min(sum(math.comb(n, j) for j in range(0, k + 1)) / 2 ** n,
                     sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n)
    mde = 2.262 * sd / math.sqrt(n) if n > 1 and np.isfinite(sd) else float("nan")
    return dict(n=n, mean=mean, sd=sd, t=t, p_normal=p_norm, wins_first_smaller=wins, ties=ties,
                p_sign=min(1.0, p_sign), mde=float(mde))


# --------------------------------------------------------------------------- core
def analyse(cube, split_ids, held_ids, qs=(1.0, 0.5), n_sizes=(2, 3, 5)):
    area = cube["area"]
    y = cube["y"]
    out = {"shapes": {"area": list(area.shape), "y": list(y.shape)},
           "clone_ids": cube["ids"], "n_drugs": len(cube["acts"]),
           "protocol": cube["protocol"].tolist()}

    def prep(endpoint):
        val = area if endpoint == "area" else y
        return val.mean(axis=2), val[:, :, 0], val[:, :, 1]  # mean, rep1, rep2

    for endpoint in ("area", "y"):
        val, rep1, rep2 = prep(endpoint)
        res = {}
        # ---- noise floor: functional computed from each replicate separately
        tech_sd = float(np.sqrt(np.mean((rep1 - rep2) ** 2) / 2.0))
        res["technical_sd"] = tech_sd
        res["between_clone_sd_mean"] = float(val.std(axis=0, ddof=1).mean())
        sd_ratio = res["between_clone_sd_mean"] / tech_sd if tech_sd > 0 else float("inf")
        res["between_over_technical"] = sd_ratio

        for q in qs:
            res[f"q={q}"] = {}
            # ---------------- Part A: existence (descriptive, all 13 clones)
            tau = float(np.median(val))
            subsets_all = [s for s in _subsets(np.arange(len(val)), 3)]
            dis, reg_mean, reg_mix = 0, [], []
            for S in subsets_all:
                # measured functional: per-clone response probability from the measured
                # (two-replicate mean) value and the technical noise, then the tail event
                jm = np.array([_soft_tail([1.0 - phi((tau - val[i, d]) / tech_sd) for i in S], q)
                               for d in range(val.shape[1])])
                m_d = np.array([val[S, d].mean() for d in range(val.shape[1])])
                s_d = np.array([val[S, d].std(ddof=1) for d in range(val.shape[1])])
                p_mean = 1.0 - phi_vec((tau - m_d) / tech_sd)
                p_mix = np.array([respond_prob(*two_point(m_d[d], s_d[d]), tau, tech_sd)
                                  for d in range(val.shape[1])])
                j0 = np.array([_soft_tail([p] * len(S), q) for p in p_mean])
                j1 = np.array([_soft_tail([p] * len(S), q) for p in p_mix])
                a0, a1 = int(np.argmax(j0)), int(np.argmax(j1))
                dis += int(a0 != a1)
                reg_mean.append(float(jm.max() - jm[a0]))
                reg_mix.append(float(jm.max() - jm[a1]))
            res[f"q={q}"]["partA"] = dict(
                subsets=len(subsets_all),
                disagreement_rate=dis / len(subsets_all),
                regret_mean_only=float(np.mean(reg_mean)),
                regret_mixture=float(np.mean(reg_mix)),
                tau=tau,
            )

            # ---------------- Part B: predictive, held-out clones only
            train, held = split_ids, held_ids
            m_d = val[train].mean(axis=0)
            s_d = val[train].std(axis=0, ddof=1)
            tau_tr = float(np.median(val[np.ix_(train, np.arange(val.shape[1]))]))
            sd_noise = tech_sd / math.sqrt(2.0)  # decisions use the two-replicate mean
            rng = np.random.default_rng(20261205)
            s_perm = s_d[rng.permutation(len(s_d))]
            rows = {}
            for n in n_sizes:
                subsets = [S for S in _subsets(held, n)]
                if not subsets:
                    continue
                regrets = {k: [] for k in ("R0_mean_only", "R1_mixture", "R2_direct_mean_order",
                                           "R3_permuted_dispersion", "R4_oracle")}
                flips = {k: 0 for k in ("R0_mean_only", "R1_mixture", "R2_direct_mean_order",
                                        "R3_permuted_dispersion")}
                for S in subsets:
                    jm = np.array([_soft_tail([1.0 - phi((tau_tr - val[i, d]) / sd_noise) for i in S], q)
                                   for d in range(val.shape[1])])
                    p_mean = 1.0 - phi_vec((tau_tr - m_d) / sd_noise)
                    p_mix = np.array([respond_prob(*two_point(m_d[d], s_d[d]), tau_tr, sd_noise)
                                      for d in range(val.shape[1])])
                    p_perm = np.array([respond_prob(*two_point(m_d[d], s_perm[d]), tau_tr, sd_noise)
                                       for d in range(val.shape[1])])
                    picks = {
                        "R0_mean_only": int(np.argmax([_soft_tail([p] * n, q) for p in p_mean])),
                        "R1_mixture": int(np.argmax([_soft_tail([p] * n, q) for p in p_mix])),
                        "R2_direct_mean_order": int(np.argmax(m_d)),
                        "R3_permuted_dispersion": int(np.argmax([_soft_tail([p] * n, q) for p in p_perm])),
                        "R4_oracle": int(np.argmax(jm)),
                    }
                    best = float(jm.max())
                    for k, d in picks.items():
                        regrets[k].append(best - float(jm[d]))
                        if k != "R4_oracle" and picks[k] != picks["R4_oracle"]:
                            flips[k] += 1
                row = {"subsets": len(subsets)}
                for k, v in regrets.items():
                    row[k] = dict(mean_regret=float(np.mean(v)), hit_rate=1.0 - flips.get(k, 0) / len(subsets)
                                  if k != "R4_oracle" else 1.0)
                row["paired_R1_minus_R0"] = paired_stats(np.subtract(regrets["R1_mixture"], regrets["R0_mean_only"]))
                row["paired_R1_minus_R3"] = paired_stats(np.subtract(regrets["R1_mixture"],
                                                                     regrets["R3_permuted_dispersion"]))
                row["paired_R1_minus_R2"] = paired_stats(np.subtract(regrets["R1_mixture"],
                                                                     regrets["R2_direct_mean_order"]))
                rows[f"n={n}"] = row
            res[f"q={q}"]["partB"] = rows

            # ---------------- noise floor for the functional itself
            j1_rep = np.array([[1.0 - phi((tau_tr - rep1[i, d]) / sd_noise) for d in range(val.shape[1])]
                               for i in held])
            j2_rep = np.array([[1.0 - phi((tau_tr - rep2[i, d]) / sd_noise) for d in range(val.shape[1])]
                               for i in held])
            res[f"q={q}"]["replicate_functional_sd"] = float((j1_rep - j2_rep).std())
        out[endpoint] = res

    out["split"] = dict(train=[cube["ids"][i] for i in split_ids],
                        held=[cube["ids"][i] for i in held_ids])
    out["leak_check"] = dict(train_held_overlap=int(len(set(split_ids) & set(held_ids))))
    return out


def _subsets(idx, n):
    import itertools
    return [tuple(int(i) for i in c) for c in itertools.combinations(list(idx), n)]


def _soft_tail(probs, q):
    """Soft version of P(at least ceil(q n) responders) for i.i.d. probabilities."""
    probs = np.clip(np.asarray(probs, float), 1e-9, 1 - 1e-9)
    n = len(probs)
    need = int(math.ceil(q * n))
    p = float(probs.mean())  # independence given the mode: equal probabilities
    return tail_prob(p, n, q)


# ------------------------------------------------------------------------ selftest
def selftest():
    """Synthetic check: a strong dispersion effect must be detectable by this pipeline."""
    rng = np.random.default_rng(0)
    n_clone, n_drug, n_rep = 13, 20, 2
    base = rng.normal(0, 1, n_drug)
    disp = np.linspace(0.2, 3.0, n_drug)  # drugs differ only in between-clone dispersion
    clone = np.array([rng.normal(0, 1) for _ in range(n_clone)])
    area = np.zeros((n_clone, n_drug, n_rep))
    for d in range(n_drug):
        per_clone = base[d] + disp[d] * clone
        area[:, d, :] = per_clone[:, None] + rng.normal(0, 0.1, (n_clone, n_rep))
    cube = dict(ids=[f"c{i}" for i in range(n_clone)], acts=[f"d{j}" for j in range(n_drug)],
                protocol=np.array(["Vemurafenib"] * 9 + ["DabTram"] * 4), area=area, y=area)
    train = np.arange(8)
    held = np.array([8, 9, 10, 11, 12])
    res = analyse(cube, train, held)
    a = res["area"]["q=1.0"]["partA"]
    assert a["disagreement_rate"] > 0.1, a
    print(json.dumps({"selftest_partA": a}, indent=1))
    print("selftest OK (synthetic numbers, never merged into results.json)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rds")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    cube = load_busch(args.rds)
    train, held = frozen_split(cube["ids"], cube["protocol"])
    res = analyse(cube, train, held)
    res["synthetic"] = False
    res["data"] = {"source": "Busch follow-up screen (follow.rds)", "endpoint": ["area", "y"],
                   "n_clones": int(cube["area"].shape[0]), "n_drugs": int(cube["area"].shape[1]),
                   "n_technical_replicates": 2}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("split", "leak_check", "data")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
