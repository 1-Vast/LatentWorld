"""P0: what a marginal-preserving lineage joint transition can and cannot buy.

Frozen plan: PROTOCOL.md (written before this file was run). Nothing here trains a
network or touches data: every quantity is a closed form or an exact enumeration on a
small synthetic system, so a residual of 1e-16 means the identity holds rather than
that an optimiser converged.

Systems
  E1-E6  K=4 discrete states, C=2 lineage modes, 2 actions ("B", "C").
  E8     2-state static/swap pair and a 2-D static/rotation pair (identifiability).

Run: python p0_discrete.py --out p0-results.json
"""
from __future__ import annotations

import argparse
import json
from math import comb

import numpy as np

RNG = np.random.default_rng(20261205)
K, C = 4, 2
TARGET = np.array([0.0, 0.0, 1.0, 1.0])  # "target response" indicator per state


def stochastic(rng, n, concentration=3.0):
    a = rng.gamma(concentration, 1.0, size=(n, n))
    return a / a.sum(axis=1, keepdims=True)


def sinkhorn_coupling(R, row_target, col_target, iters=400):
    """Non-negative F with row sums row_target and column sums col_target (C x K)."""
    F = R.copy()
    for _ in range(iters):
        F *= (row_target / F.sum(axis=1))[:, None]
        F *= (col_target / F.sum(axis=0))[None, :]
    return F


def mode_kernels(P, R, beta):
    """K[a][c, i, j] = P(Z'=j | Z=i, U=c, a) with the marginal identity imposed at beta.

    R[a, c, i, :] is the learned non-negative mode reference; beta[c, i] is the current
    responsibility P(U=c | Z=i), which sums to 1 over c for each i.
    """
    A = P.shape[0]
    Kmat = np.zeros((A, C, K, K))
    resid = 0.0
    for a in range(A):
        for i in range(K):
            b = beta[:, i]
            if b.sum() <= 0 or b.max() <= 1e-12:
                Kmat[a, :, i, :] = P[a, i, :][None, :]  # unidentified source state
                continue
            F = sinkhorn_coupling(R[a, :, i, :], b, P[a, i, :])
            Kmat[a, :, i, :] = F / b[:, None]
            resid = max(resid, np.abs(F.sum(axis=1) - b).max(), np.abs(F.sum(axis=0) - P[a, i, :]).max())
    return Kmat, resid


def step(m, Kmat, a):
    """m[c, i] -> m'[c, j] = sum_i m[c, i] K[a][c, i, j]."""
    return np.einsum("ci,cij->cj", m, Kmat[a])


def marginal(m):
    return m.sum(axis=0)


def responsibilities(m):
    p = marginal(m)
    return np.divide(m, p[None, :], out=np.zeros_like(m), where=p[None, :] > 1e-15)


def weights(m):
    """Normalised weights over the joint (c, i) space."""
    return m / m.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="p0-results.json")
    args = ap.parse_args()

    out = {"synthetic": True, "note": "closed-form/enumerated quantities, no learning",
           "seed": 20261205, "claims": {}}

    # ---------------------------------------------------------------- setup
    P = np.stack([stochastic(RNG, K), stochastic(RNG, K)])  # P[a, i, j]
    pref = np.array([[2.0, 1.0, 0.4, 0.4], [0.4, 0.4, 1.0, 2.0]])  # each mode prefers a half
    R = np.zeros((2, C, K, K))
    for a in range(2):
        for i in range(K):
            for c in range(C):
                R[a, c, i, :] = pref[c] * (0.5 + P[a, i, :])
    pi = np.array([0.5, 0.5])
    p0 = np.array([0.7, 0.1, 0.1, 0.1])
    m0 = pi[:, None] * p0[None, :]
    path = [0, 1, 0, 1, 0]
    u_util = RNG.random(K)  # per-state utility, one task readout

    # ---------------------------------------------------- E1 legality / H-A
    m = m0.copy()
    ref = p0.copy()
    worst = 0.0
    beta_drift = 0.0
    beta_before = responsibilities(m)
    resid = 0.0
    for a in path:
        Kmat, resid = mode_kernels(P, R, responsibilities(m))
        m = step(m, Kmat, a)
        ref = ref @ P[a]
        worst = max(worst, np.abs(marginal(m) - ref).max())
        beta_after = responsibilities(m)
        beta_drift = max(beta_drift, np.abs(beta_after - beta_before).max())
        beta_before = beta_after
    out["claims"]["H_A_marginal_preserved"] = {
        "sup_err_after_5_steps": float(worst),
        "sinkhorn_residual": float(resid),
        "max_beta_change_per_step": float(beta_drift),
        "verdict": "pass" if worst <= 1e-13 else "FAIL",
    }

    # ------------------------------------- E2 average utility: zero gain / H-B
    u = RNG.random((2, K))  # per-state utility of action a
    pB, pC = p0 @ P[0], p0 @ P[1]
    J_marg = np.array([pB @ u[0], pC @ u[1]])

    Km0, _ = mode_kernels(P, R, responsibilities(m0))
    mB, mC = step(m0, Km0, 0), step(m0, Km0, 1)
    J_belief = np.array([np.einsum("cj,j->", mB, u[0]), np.einsum("cj,j->", mC, u[1])])
    zero_gain = float(np.abs(J_belief - J_marg).max())

    # what it costs to get a nonzero average gain: drop the marginal constraint
    Kun = np.zeros_like(Km0)
    for a in range(2):
        for c in range(C):
            for i in range(K):
                Kun[a, c, i, :] = R[a, c, i, :] / R[a, c, i, :].sum()
    muB, muC = step(m0, Kun, 0), step(m0, Kun, 1)
    J_un = np.array([np.einsum("cj,j->", muB, u[0]), np.einsum("cj,j->", muC, u[1])])
    marginal_err_un = float(max(np.abs(marginal(muB) - pB).max(), np.abs(marginal(muC) - pC).max()))
    out["claims"]["H_B_average_utility_zero_gain"] = {
        "J_marginal_only": J_marg.tolist(),
        "J_marginal_preserving_belief": J_belief.tolist(),
        "abs_gain": zero_gain,
        "argmax_marginal": int(np.argmax(J_marg)),
        "argmax_belief": int(np.argmax(J_belief)),
        "unconstrained_mixture_gain": (J_un - J_marg).tolist(),
        "unconstrained_marginal_error": marginal_err_un,
        "verdict": "pass" if zero_gain <= 1e-13 else "FAIL",
    }

    # ------------------------------------------ E3 observation channel / H-C
    # Decision-time belief: state-dependent mode composition (this is what a joint model
    # actually holds after the first segment); with a state-independent composition the
    # observation provably cannot move the marginal.
    beta_dec = np.array([[0.70, 0.60, 0.40, 0.30], [0.30, 0.40, 0.60, 0.70]])
    p_dec = p0 @ P[0]
    m_dec = beta_dec * p_dec[None, :]
    Kdec, _ = mode_kernels(P, R, beta_dec)

    def utility_gap(Kmat, util):
        return np.array([[(Kmat[0, c, i, :] - Kmat[1, c, i, :]) @ util for i in range(K)]
                         for c in range(C)])

    d_dec = utility_gap(Kdec, u_util)
    q = np.array([[0.80, 0.80, 0.20, 0.20], [0.20, 0.20, 0.80, 0.80]])  # P(phenotype A | c, i)

    def posterior(m_cur, obs):
        L = q if obs == 0 else (1.0 - q)
        w = m_cur * L
        return w / w.sum(), L

    w_dec = weights(m_dec)
    d_prior = float((w_dec * d_dec).sum())
    rows = []
    identity_err = 0.0
    drift = 0.0
    flips = 0
    for obs in (0, 1):
        post, L = posterior(m_dec, obs)
        d_post = float((weights(post) * d_dec).sum())
        EL = float((w_dec * L).sum())
        cov = float((w_dec * (d_dec - d_prior) * (L - EL)).sum())
        ident = abs((d_post - d_prior) - cov / EL)
        identity_err = max(identity_err, ident)
        md = float(np.abs(marginal(post) - p_dec).max())
        drift = max(drift, md)
        rows.append({"obs": obs, "d_prior": d_prior, "d_post": d_post,
                     "d_post_minus_prior": d_post - d_prior, "cov_over_EL": cov / EL,
                     "identity_residual": ident, "marginal_drift": md})
        flips += int(np.sign(d_post) != np.sign(d_prior))

    # Near-tie design: choose the utility readout almost orthogonal to the expected
    # action difference, so the prior gap is small compared with the information the
    # observation carries. This is the only regime in which an observation can reorder
    # two actions, and it is what the algebra predicts, not a tuned win.
    v_act = np.einsum('ci,cij->j', w_dec, Kdec[0] - Kdec[1])  # expected next-state difference
    u0 = RNG.random(K)
    u_perp = u0 - (u0 @ v_act) / (v_act @ v_act) * v_act
    u_des = u_perp + 0.002 * v_act / np.linalg.norm(v_act)
    d_des = utility_gap(Kdec, u_des)
    d_prior_des = float((w_dec * d_des).sum())
    tie_rows = []
    tie_flips = 0
    for obs in (0, 1):
        post, L = posterior(m_dec, obs)
        d_post_des = float((weights(post) * d_des).sum())
        tie_rows.append({"obs": obs, "gap_prior": d_prior_des, "gap_post": d_post_des})
        tie_flips += int(np.sign(d_post_des) != np.sign(d_prior_des))

    out["claims"]["H_C_observation_is_the_channel"] = {
        "identity_residual_max": identity_err,
        "per_observation": rows,
        "marginal_drift_max": drift,
        "gap_change_share_of_prior_gap": float(max(abs(r["d_post_minus_prior"]) for r in rows)
                                               / abs(d_prior)),
        "near_tie_utility": {
            "prior_gap": d_prior_des,
            "per_observation": tie_rows,
            "ranking_flipped": bool(tie_flips > 0),
            "max_info_gain": float(max(abs(r["gap_post"] - r["gap_prior"]) for r in tie_rows)),
        },
        "verdict": "pass" if identity_err <= 1e-13 else "FAIL",
    }

    # ------------------------------ E4 nonlinear population functional / H-D
    q_frac, n_cells = 0.6, 8
    need = int(np.ceil(q_frac * n_cells))

    def tail_binom(n, k, p):
        p = min(max(p, 0.0), 1.0)
        return float(sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)))

    rows4 = {}
    for a in range(2):
        # P(Z=i | U=c) = m_ci / m_c.; the constraint guarantees the *mixture* mean matches
        mode_mass = m_dec.sum(axis=1)
        v_c = np.array([sum((m_dec[c, i] / mode_mass[c]) * (Kdec[a, c, i, :] @ TARGET)
                            for i in range(K)) for c in range(C)])
        mix_w = mode_mass / mode_mass.sum()
        vbar = float(mix_w @ v_c)
        J_mix = float(sum(mix_w[c] * tail_binom(n_cells, need, v_c[c]) for c in range(C)))
        J_single = tail_binom(n_cells, need, vbar)
        rows4[f"action_{a}"] = {"per_mode_prob": v_c.tolist(), "mean_prob": vbar,
                                "J_mixture_kernel": J_mix, "J_mean_matched_single": J_single,
                                "abs_gap": abs(J_mix - J_single)}
    # the mean per-cell target probability must be identical between the two models
    mean_gap = float(abs(rows4["action_0"]["mean_prob"]
                         - float(weights(step(m_dec, Kdec, 0)).sum(axis=0) @ TARGET)))
    gap_max = max(v["abs_gap"] for v in rows4.values())
    am_mix = int(np.argmax([rows4["action_0"]["J_mixture_kernel"], rows4["action_1"]["J_mixture_kernel"]]))
    am_single = int(np.argmax([rows4["action_0"]["J_mean_matched_single"],
                               rows4["action_1"]["J_mean_matched_single"]]))
    out["claims"]["H_D_nonlinear_population_channel"] = {
        "n_cells": n_cells, "q": q_frac, "per_action": rows4, "max_gap": gap_max,
        "mean_per_cell_prob_gap": mean_gap,
        "argmax_mixture": am_mix, "argmax_mean_matched": am_single,
        "argmax_differs": bool(am_mix != am_single),
        "verdict": "pass" if gap_max > 0.01 else "not established",
    }

    # ---------------------- E5 re-projection after observation destroys info / H-E
    post, L = posterior(m_dec, 0)
    p_ref = marginal(m_dec)
    pm = marginal(post)
    reproj = post * np.divide(p_ref[None, :], pm[None, :],
                              out=np.zeros_like(post), where=pm[None, :] > 1e-15)
    reproj = reproj * (post.sum() / reproj.sum())
    L2 = (1.0 - q)  # a second, held-out sister: the other phenotype

    def nll(mx):
        like = float((mx * L2).sum() / mx.sum())
        return -np.log(max(like, 1e-300))

    # Proper scoring: the honest posterior must beat the re-projected one *in expectation*
    # over the held-out sister's outcome, under the true generative probability of that
    # outcome. A single realised outcome can go either way and is not a test.
    L1 = q if True else q
    wts = weights(m_dec)
    denom = float((wts * L1).sum())
    p_true = {o2: float((wts * L1 * (q if o2 == 0 else (1.0 - q))).sum() / denom) for o2 in (0, 1)}
    exp_nll = {}
    for name, mx in (("honest", post), ("reprojected", reproj)):
        wm = weights(mx)
        exp_nll[name] = float(sum(p_true[o2] * -np.log(max(float((wm * (q if o2 == 0 else (1.0 - q))).sum()), 1e-300))
                                 for o2 in (0, 1)))
    out["claims"]["H_E_reprojection_cost"] = {
        "true_outcome_probs_for_heldout_sister": p_true,
        "expected_nll_honest": exp_nll["honest"],
        "expected_nll_reprojected": exp_nll["reprojected"],
        "cost_nats": exp_nll["reprojected"] - exp_nll["honest"],
        "realised_single_outcome_nll": {"honest": nll(post), "reprojected": nll(reproj)},
        "marginal_drift_removed": float(np.abs(marginal(reproj) - p_ref).max()),
        "verdict": "pass" if exp_nll["reprojected"] - exp_nll["honest"] > 1e-6 else "FAIL",
    }

    # ------------------- E6 the identity cannot hold for every posterior / H-F
    i0 = 0
    Amat, bvec = [], []
    for r in range(C):  # beta^(r) = e_r
        M = np.zeros((K, C * K))
        M[:, r * K:(r + 1) * K] = np.eye(K)
        Amat.append(M)
        bvec.append(P[0, i0, :])
    for c in range(C):  # row stochasticity
        M = np.zeros((1, C * K))
        M[0, c * K:(c + 1) * K] = 1.0
        Amat.append(M)
        bvec.append(np.array([1.0]))
    sol, *_ = np.linalg.lstsq(np.vstack(Amat), np.concatenate(bvec), rcond=None)
    Ksol = sol.reshape(C, K)
    dev = float(np.abs(Ksol - P[0, i0, :][None, :]).max())
    out["claims"]["H_F_constraint_self_defeating"] = {
        "max_dev_of_K_c_from_P_row": dev,
        "solved_K": Ksol.tolist(),
        "reference_row": P[0, i0, :].tolist(),
        "verdict": "pass" if dev <= 1e-12 else "FAIL",
    }

    # ------------------------------- E8 identifiability of dynamics / H-H
    unif = np.array([0.5, 0.5])
    ident, swap = np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]])
    marg_gap = float(max(np.abs(unif @ np.linalg.matrix_power(ident, t)
                                - unif @ np.linalg.matrix_power(swap, t)).max() for t in (1, 2, 3, 5)))
    # paired longitudinal evidence separates them
    pairs = np.array([[0, 0]] * 5 + [[1, 1]] * 5 + [[0, 1]] * 1, dtype=int)

    def trans_nll(T):
        return float(-np.mean([np.log(max(T[int(a), int(b)], 1e-300)) for a, b in pairs]))

    n = 4000
    z = RNG.normal(size=(n, 2))
    omega, h = 0.7, 0.35
    Rot = np.array([[np.cos(omega * h), -np.sin(omega * h)], [np.sin(omega * h), np.cos(omega * h)]])
    z_rot = z @ Rot.T

    def mmd(a, b, seed=7):
        r = np.random.default_rng(seed)
        a = a[r.choice(len(a), min(1500, len(a)), replace=False)]
        b = b[r.choice(len(b), min(1500, len(b)), replace=False)]
        d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        def k(x, y):
            return np.exp(-((x[:, None, :] - y[None, :, :]) ** 2).sum(-1) / (2 * np.median(d)))
        return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())

    mmd_marginal = mmd(z_rot, z)                    # same distribution, different draws
    mmd_null = mmd(z[:1500], z[1500:3000], seed=13)  # null: two independent draws
    msd = float(((z_rot - z) ** 2).sum(axis=1).mean())
    out["claims"]["H_H_identifiability"] = {
        "two_state_marginal_gap_any_horizon": marg_gap,
        "two_state_paired_nll_identity": trans_nll(ident),
        "two_state_paired_nll_swap": trans_nll(swap),
        "mmd_rotated_vs_unrotated": mmd_marginal,
        "mmd_null_two_draws": mmd_null,
        "matched_trajectory_msd_static_vs_rotation": msd,
        "verdict": "pass" if (marg_gap <= 1e-15 and msd > 0.05
                              and abs(mmd_marginal - mmd_null) < 10 * mmd_null + 1e-3) else "FAIL",
    }

    # ------------------- E9 marginal-blind but joint-visible / H-I (gauge test)
    # Two *different* lineage mechanisms that the constraint forces to have identical
    # marginals at every step: the modes' response preferences are exchanged
    # (R_alt[:, c] = R[:, 1-c]) while the mode composition is untouched. Any marginal
    # statistic must see nothing; a sister-level statistic must see the difference.
    # (i) exchanging the mode labels is a true symmetry (a relabelling, not a different
    # mechanism); (ii) sharpening the mode separation is a genuinely different lineage
    # mechanism (stronger commitment) that the marginal constraint must still hide.
    R_perm = np.stack([R[:, 1], R[:, 0]], axis=1)
    pref_alt = pref ** 3.0
    R_alt = np.zeros_like(R)
    for a in range(2):
        for i in range(K):
            for c in range(C):
                R_alt[a, c, i, :] = pref_alt[c] * (0.5 + P[a, i, :])

    def run_system(Rsys, steps=3):
        mm = m0.copy()
        margs = [marginal(mm).copy()]
        for a in path[:steps]:
            Ks, _ = mode_kernels(P, Rsys, responsibilities(mm))
            mm = step(mm, Ks, a)
            margs.append(marginal(mm).copy())
        return mm, margs

    def sister_both(mm, Rsys):
        """P(two sisters of one clone both reach the target set) given the belief."""
        Ks, _ = mode_kernels(P, Rsys, responsibilities(mm))
        mass = mm.sum(axis=1)
        v = np.array([sum((mm[c, i] / mass[c]) * (Ks[0, c, i, :] @ TARGET) for i in range(K))
                      for c in range(C)])
        w = mass / mass.sum()
        return float((w * v ** 2).sum())

    m_true, margs_true = run_system(R)
    m_alt, margs_alt = run_system(R_alt)
    m_perm, margs_perm = run_system(R_perm)
    marg_gap = float(np.abs(np.array(margs_true) - np.array(margs_alt)).max())
    marg_gap_perm = float(np.abs(np.array(margs_true) - np.array(margs_perm)).max())
    ref_roll = p0.copy()
    ref_path = [ref_roll]
    for a in path[:3]:
        ref_roll = ref_roll @ P[a]
        ref_path.append(ref_roll.copy())
    ref_gap = float(np.abs(np.array(margs_true) - np.array(ref_path)).max())
    j_true = sister_both(m_true, R)
    j_alt = sister_both(m_alt, R_alt)
    j_perm = sister_both(m_perm, R_perm)
    out["claims"]["H_I_marginal_blind_joint_visible"] = {
        "marginal_gap_between_two_lineage_mechanisms": marg_gap,
        "marginal_gap_to_reference": ref_gap,
        "sister_both_target_true_mechanism": j_true,
        "sister_both_target_sharpened_mechanism": j_alt,
        "sister_statistic_gap": abs(j_true - j_alt),
        "label_permutation_is_a_symmetry": {"marginal_gap": marg_gap_perm,
                                            "sister_gap": abs(j_true - j_perm)},
        "verdict": "pass" if marg_gap <= 1e-13 and ref_gap <= 1e-13
                   and abs(j_true - j_alt) > 1e-2 else "FAIL",
    }

    # ------------- E10 (post-review, not pre-registered): does the dispersion change
    # the DRUG CHOICE? Scan (N, q): mixture-kernel decoder vs mean-matched decoder.
    grid = []
    disagree = 0
    total_cells = 0
    mass = m_dec.sum(axis=1)
    mix_w = mass / mass.sum()
    for n_cells in (4, 6, 8, 12, 16, 24):
        for qf in (0.4, 0.5, 0.6, 0.7, 0.8):
            k_need = int(np.ceil(qf * n_cells))
            vals_mix, vals_single = [], []
            for a in range(2):
                v_c = np.array([sum((m_dec[c, i] / mass[c]) * (Kdec[a, c, i, :] @ TARGET)
                                    for i in range(K)) for c in range(C)])
                vbar = float(mix_w @ v_c)
                vals_mix.append(float(sum(mix_w[c] * tail_binom(n_cells, k_need, v_c[c])
                                          for c in range(C))))
                vals_single.append(tail_binom(n_cells, k_need, vbar))
            am, asi = int(np.argmax(vals_mix)), int(np.argmax(vals_single))
            total_cells += 1
            disagree += int(am != asi)
            grid.append({"n": n_cells, "q": qf, "J_mix": vals_mix, "J_single": vals_single,
                         "argmax_mix": am, "argmax_single": asi})
    out["claims"]["H_J_selection_channel"] = {
        "grid_cells": total_cells, "argmax_disagreements": disagree,
        "disagreement_rate": disagree / total_cells,
        "note": "post-review extension; identical per-cell means by construction",
        "verdict": "pass" if disagree > 0 else "channel empty on this grid",
    }

    # ------------- E11 (post-review): an UPPER BOUND on how much any lineage-conditioned
    # belief can move an action advantage, in terms of the belief shift itself.
    #   |E_post[d] - E_prior[d]| <= (max d - min d) * TV(q_post, q_prior)
    #                                <= (max d - min d) * sqrt(I(U;O)/2)   (Pinsker)
    spread = float(d_dec.max() - d_dec.min())
    bounds = []
    for obs in (0, 1):
        post, L = posterior(m_dec, obs)
        q_post, q_prior = weights(post), weights(m_dec)
        tv = 0.5 * float(np.abs(q_post - q_prior).sum())
        delta = float((q_post * d_dec).sum() - (q_prior * d_dec).sum())
        # I(U;O): mode marginal before/after, plus observation entropy
        p_o = np.array([float((q_prior * (q if o == 0 else (1 - q))).sum()) for o in (0, 1)])
        mi = 0.0
        for o in (0, 1):
            post_o, _ = posterior(m_dec, o)
            b_post = post_o.sum(axis=0)
            b_prior = q_prior.sum(axis=0)
            for c in range(C):
                if b_post[c] > 0 and b_prior[c] > 0:
                    mi += p_o[o] * b_post[c] * np.log(b_post[c] / b_prior[c])
        tv_bound = spread * tv
        mi_bound = spread * float(np.sqrt(max(mi, 0.0) / 2.0))
        bounds.append({"obs": obs, "delta": delta, "tv": tv, "mutual_information": mi,
                       "tv_bound": tv_bound, "pinsker_bound": mi_bound,
                       "slack_tv": tv_bound / abs(delta) if delta else None,
                       "slack_pinsker": mi_bound / abs(delta) if delta else None})
    out["claims"]["H_K_advantage_change_upper_bound"] = {
        "d_spread": spread, "per_observation": bounds,
        "verdict": "pass" if all(b["tv_bound"] >= abs(b["delta"]) - 1e-12 for b in bounds)
                   and all(b["pinsker_bound"] >= abs(b["delta"]) - 1e-12 for b in bounds) else "FAIL",
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out["claims"], indent=2, ensure_ascii=False)[:6000])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
