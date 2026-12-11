"""P3-multistep v2: exact-enumeration test of how the marginal-preserving joint (belief) state
enters a T-step intervention with a LOCAL, NOISY observation.

Protocol: PROTOCOL.md + amendment A1 (v1 implementation errors: M1 did not use the observation,
exact observations make marginal re-projection infeasible on the support, CVaR readout degenerate).

Variants (all evaluated on the UNOBSERVED lineage / the population):
  M0  no observation at all (the reference prediction B)
  M1  strong same-information baseline: independent (product) prior + SAME noisy observation
      applied to the observed lineage's marginal; unobserved lineage keeps its reference marginal
  J1  this design: correlated prior Pi_0 (identical marginals to M1) -> transport -> observe
      (T2) -> transport the POSTERIOR -> readout at T   [no re-projection]
  R1  naive implementation: same as J1, but after T2 Sinkhorn re-project the joint onto the
      reference marginals at t_obs (the "keep reference marginals" step)
  Jh  finite-sample: correlated prior estimated from n lineage observations (add-0.5 smoothing)

Readouts:
  mean2 : E[f(x_2)]
  min   : E[min_i f(x_i)]
  cvar  : CVaR_0.3 of min_i f(x_i)

Run:
  python mstep.py --selftest
  python mstep.py --out mstep-results.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

S = 4
FSCORE = np.array([0.15, 0.45, 1.00, 0.30])
ALPHA = 0.3
OBS_MODE = 2
OBS_LIN = 0
EPS_OBS = 0.1                      # soft-observation noise
BASE_LAMBDA = {(0, 0): 0.85, (0, 1): 0.60, (0, 2): 0.30,
               (1, 0): 0.80, (1, 1): 0.55, (1, 2): 0.25}
PITARGET = {(0, 0): np.array([0.70, 0.20, 0.07, 0.03]),
            (0, 1): np.array([0.40, 0.30, 0.20, 0.10]),
            (0, 2): np.array([0.15, 0.25, 0.40, 0.20]),
            (1, 0): np.array([0.65, 0.25, 0.08, 0.02]),
            (1, 1): np.array([0.35, 0.35, 0.20, 0.10]),
            (1, 2): np.array([0.12, 0.23, 0.45, 0.20])}
LAM = dict(BASE_LAMBDA)


def kernel(lineage, action):
    lam = LAM[(lineage, action)]
    pi = PITARGET[(lineage, action)]
    return lam * np.eye(S) + (1.0 - lam) * np.outer(pi, np.ones(S))     # K[x', x], columns sum 1


def prior(rho):
    """Correlated prior with UNIFORM marginals; rho = comonotone mass (gauge-matched to product)."""
    return rho * np.eye(S) / S + (1.0 - rho) * np.ones((S, S)) / (S * S)


def lik_soft(mode, eps):
    v = np.full(S, eps / S)
    v[mode] = 1.0 - eps
    return v


def transport(P, k1, k2):
    return k1 @ P @ k2.T


def propagate(P, actions):
    for a0, a1 in actions:
        P = transport(P, kernel(0, a0), kernel(1, a1))
    return P


def marg(P):
    return P.sum(axis=1), P.sum(axis=0)


def sinkhorn_to(P, r1, r2, iters=100000, tol=1e-13):
    """Alternating row/column scaling (Sinkhorn). Returns the scaled matrix; the caller reports
    the achieved residual so an unconverged projection cannot be mistaken for a result."""
    q = P / P.sum()
    for _ in range(iters):
        m1, _ = marg(q)
        q = q * np.where(m1 > 0, r1 / np.maximum(m1, 1e-300), 1.0)[:, None]
        _, m2 = marg(q)
        q = q * np.where(m2 > 0, r2 / np.maximum(m2, 1e-300), 1.0)[None, :]
        if max(np.abs(marg(q)[0] - r1).max(), np.abs(marg(q)[1] - r2).max()) < tol:
            break
    return q


def apply_obs(P, l):
    Q = P * np.outer(l, np.ones(S))
    return Q / Q.sum()


def scores():
    f1 = np.repeat(FSCORE, S)
    f2 = np.tile(FSCORE, S)
    return np.minimum(f1, f2), f2


SMIN, F2 = scores()


def cvar(vals, p, alpha=ALPHA):
    o = np.argsort(vals)
    v, w = vals[o], p[o]
    mass = acc = wsum = 0.0
    for vi, wi in zip(v, w):
        take = min(wi, alpha - mass)
        if take <= 0:
            break
        acc += take * vi
        wsum += take
        mass += take
    return acc / max(wsum, 1e-300)


READ = {
    "mean2": lambda P: float(np.dot(P.sum(axis=0), FSCORE)),
    "min": lambda P: float(np.dot(P.ravel(), SMIN)),
    "cvar": lambda P: float(cvar(SMIN, P.ravel())),
}


def joint_lik_given_x0(t_obs, eps):
    """P(observation | x1(0)) for the soft likelihood, as a vector over x1(0)."""
    k = np.eye(S)
    for _ in range(t_obs):
        k = kernel(0, 0) @ k
    return k.T @ lik_soft(OBS_MODE, eps)


def readout_direct(P0, t_obs, a_pre, a_post, T, readout, eps):
    """Bug check (Prop 2), independent route: weight the INITIAL joint by P(o|x1(0)), then push
    the weighted initial distribution forward T steps with the full product transition."""
    # explicit path enumeration: prior x0 -> (t_obs steps) -> likelihood -> (T-t_obs steps)
    def push(x1, x2, steps, a):
        d = np.zeros((S, S))
        d[x1, x2] = 1.0
        k0, k1 = kernel(0, a), kernel(1, a)
        for _ in range(steps):
            d = transport(d, k0, k1)
        return d

    pre = [(a_pre, a_pre)] * t_obs
    lv = lik_soft(OBS_MODE, eps)
    P = np.zeros((S, S))
    Z = 0.0
    for i in range(S):
        for j in range(S):
            for a in range(S):
                for b in range(S):
                    w = P0[i, j] * transport_step(i, j, a, b, pre) * lv[a]
                    if w == 0:
                        continue
                    P += w * push(a, b, T - t_obs, a_post)
                    Z += w
    return READ[readout](P / Z)


def transport_step(i, j, a, b, pre):
    """P(x(1)=(a,b) | x(0)=(i,j)) for the pre-observation action sequence."""
    d = np.zeros((S, S))
    d[i, j] = 1.0
    for a0, _ in pre:
        d = transport(d, kernel(0, a0), kernel(1, a0))
    return d[a, b]


def run_case(rho, T, t_obs, readout, a_pre=0, a_post=0, eps=EPS_OBS, n_prior=None, seed=20261205):
    P0 = prior(rho)
    if n_prior is not None:
        rng = np.random.default_rng(seed)
        flat = P0.ravel() / P0.sum()
        draws = rng.choice(len(flat), size=n_prior, p=flat)
        counts = np.bincount(draws, minlength=len(flat)).reshape(S, S)
        P0 = (counts + 0.5) / (n_prior + 0.5 * S * S)
    l = lik_soft(OBS_MODE, eps)
    pre = [(a_pre, a_pre)] * t_obs
    post = [(a_post, a_post)] * (T - t_obs)
    Pt = propagate(P0, pre) if t_obs > 0 else P0.copy()
    m1_ref, m2_ref = marg(Pt)
    # M0: no observation
    m0 = READ[readout](propagate(P0, pre + post))
    # J1: transport -> observe -> transport the posterior
    j1 = READ[readout](propagate(apply_obs(Pt, l), post))
    # M1: product prior, same observation applied to the observed lineage only
    Pprod = np.outer(m1_ref, m2_ref)
    m1 = READ[readout](propagate(apply_obs(Pprod, l), post))
    # R1: J1 posterior re-projected onto the reference marginals (Sinkhorn), then transport
    r1 = READ[readout](propagate(sinkhorn_to(apply_obs(Pt, l), m1_ref, m2_ref), post))
    # bug check
    chk = abs(j1 - readout_direct(P0, t_obs, a_pre, a_post, T, readout, eps))
    return {"m0": m0, "m1": m1, "j1": j1, "r1": r1, "identity_residual": chk,
            "gain_j1": j1 - m0, "gain_m1": m1 - m0, "gain_r1": r1 - m0,
            "joint_share": (j1 - m1) / (j1 - m0) if abs(j1 - m0) > 1e-14 else None,
            "sinkhorn_residual": float(max(np.abs(marg(sinkhorn_to(apply_obs(Pt, l), m1_ref, m2_ref))[0] - m1_ref).max(),
                                           np.abs(marg(sinkhorn_to(apply_obs(Pt, l), m1_ref, m2_ref))[1] - m2_ref).max()))}


GRID = [(rho, T, t) for rho in (0.0, 0.25, 0.5, 0.75, 1.0)
        for T, t in ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (4, 1), (4, 3), (5, 0))]
READOUTS = ("mean2", "min", "cvar")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mstep-results.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        for rho in (0.0, 0.5):
            r = run_case(rho, 3, 1, "min")
            print(f"rho={rho} j1={r['j1']:.6f} m1={r['m1']:.6f} m0={r['m0']:.6f} "
                  f"r1={r['r1']:.6f} resid={r['identity_residual']:.2e} sinkhorn={r['sinkhorn_residual']:.2e}")
        return

    out = {"config": {"S": S, "FSCORE": FSCORE.tolist(), "ALPHA": ALPHA, "OBS_MODE": OBS_MODE,
                      "EPS_OBS": EPS_OBS, "seed": 20261205},
           "design": {}, "sens_eps": {}, "finite_sample": {}, "decision": {}}

    for rho, T, t in GRID:
        for ro in READOUTS:
            out["design"][f"rho={rho}|T={T}|t={t}|{ro}"] = run_case(rho, T, t, ro)
    for eps in (0.02, 0.3):
        for rho in (0.5, 1.0):
            for ro in READOUTS:
                out["sens_eps"][f"eps={eps}|rho={rho}|{ro}"] = run_case(rho, 3, 1, ro, eps=eps)

    for rho in (0.25, 0.5, 0.75):
        for n in (20, 50, 200, 1000):
            for ro in READOUTS:
                out["finite_sample"][f"rho={rho}|n={n}|{ro}"] = run_case(rho, 3, 1, ro, n_prior=n)

    for rho in (0.25, 0.5, 0.75):
        for T, t in ((3, 1), (4, 2), (5, 1)):
            for ro in READOUTS:
                vals = {tag: run_case(rho, T, t, ro, a_pre=a, a_post=a)
                        for tag, a in (("A", 0), ("B", 1), ("C", 2))}
                truth = {k: v["j1"] for k, v in vals.items()}
                best = max(truth, key=truth.get)
                row = {"truth": truth, "oracle_choice": best}
                for rule in ("j1", "m1", "r1", "m0"):
                    pred = {k: v[rule] for k, v in vals.items()}
                    pick = max(pred, key=pred.get)
                    row[rule] = {"pick": pick, "regret": truth[best] - truth[pick]}
                out["decision"][f"rho={rho}|T={T}|t={t}|{ro}"] = row

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=float)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
