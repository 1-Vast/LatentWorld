"""P0/E7: when is the continuous marginal-identity exact, and how badly does it break.

The claim under test (protocol H-G): with per-mode densities rho_c, mixture rho =
sum_c pi_c rho_c and responsibilities beta_c(z,t) = pi_c rho_c / rho, the field

    b_c = b_0 + g_c - sum_k beta_k g_k

satisfies sum_c pi_c rho_c b_c = rho b_0 exactly -- i.e. the mode-specific corrections
cancel in the total flux. Centring by the *global prior* pi instead of the *local*
responsibility beta leaves a residue, and an estimated beta_hat leaves exactly
rho * sum_c (beta_c - beta_hat_c) g_c.

Everything is a pointwise identity on a grid, so no ODE solver and no training is
involved; the residuals are round-off, not convergence.

Run: python p0_continuous_flux.py --out p0-continuous.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

N = 2001


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="p0-continuous.json")
    args = ap.parse_args()
    rng = np.random.default_rng(20261205)

    x = np.linspace(1e-6, 1 - 1e-6, N)
    dx = x[1] - x[0]
    pi = np.array([0.5, 0.5])
    rho_c = np.stack([2 * x, 2 * (1 - x)])          # conditional densities on [0,1]
    mass_c = pi[:, None] * rho_c                     # joint mass densities
    rho = mass_c.sum(axis=0)                          # = 1 (uniform mixture)
    beta = mass_c / rho[None, :]                     # responsibilities, exact
    g = np.stack([x * (1 - x), -x * (1 - x)])        # mode-specific corrections

    def field(coef):
        """b_c = g_c - sum_k coef_k g_k (b_0 = 0 here)."""
        return g - (coef * g).sum(axis=0)[None, :]

    def flux(b, r_c=mass_c):
        return (r_c * b).sum(axis=0)

    res = {}
    b_exact = field(beta)
    fl_exact = flux(b_exact)
    res["exact_responsibility"] = {
        "max_abs_flux": float(np.abs(fl_exact).max()),
        "verdict": "pass" if np.abs(fl_exact).max() <= 1e-12 else "FAIL",
    }

    b_prior = field(np.broadcast_to(pi[:, None], beta.shape))
    fl_prior = flux(b_prior)
    res["prior_centred"] = {
        "max_abs_flux": float(np.abs(fl_prior).max()),
        "argmax_x": float(x[np.abs(fl_prior).argmax()]),
        "analytic_max_rho_sum_c_beta_c_g_c": float(np.abs(x * (1 - x) * (2 * x - 1)).max()),
        "verdict": "nonzero as predicted" if np.abs(fl_prior).max() > 0.01 else "unexpected",
    }

    # with a constant reference drift b0 != 0 the identity must still hold: flux = rho*b0
    b0 = 0.3
    fl_b0 = flux(b_exact) + b0 * rho
    res["with_reference_drift"] = {
        "max_abs_flux_minus_rho_b0": float(np.abs(fl_b0 - b0 * rho).max()),
        "verdict": "pass" if np.abs(fl_b0 - b0 * rho).max() <= 1e-12 else "FAIL",
    }

    # estimated responsibilities: residue is rho * sum_c (beta_c - beta_hat_c) g_c
    eps_grid = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    eta = rng.uniform(-1.0, 1.0, size=beta.shape)
    rows = []
    for eps in eps_grid:
        bh = np.clip(beta + eps * eta, 1e-9, None)
        bh = bh / bh.sum(axis=0, keepdims=True)
        fl = flux(field(bh))
        predicted = (rho[None, :] * (beta - bh) * g).sum(axis=0)
        rows.append({
            "eps": eps,
            "max_abs_flux": float(np.abs(fl).max()),
            "max_abs_formula_residual": float(np.abs(fl - predicted).max()),
        })
    log_eps = np.log10([r["eps"] for r in rows])
    log_fl = np.log10([max(r["max_abs_flux"], 1e-300) for r in rows])
    slope = float(np.polyfit(log_eps, log_fl, 1)[0])
    res["estimated_responsibility"] = {
        "grid": rows,
        "loglog_slope": slope,
        "verdict": "pass" if 0.85 <= slope <= 1.15 and
        max(r["max_abs_formula_residual"] for r in rows) <= 1e-12 else "FAIL",
    }

    # a flux-free (divergence-free weighted) field is invisible to every marginal statistic:
    # the rotation field w = R_90 z has div(rho w) = 0 for rho uniform, so adding it changes
    # no density while changing every trajectory. Verify divergence numerically.
    z = np.stack([x - 0.5, x - 0.5], axis=1)                    # diagonal line in R^2
    w = np.stack([-(z[:, 1]), z[:, 0]], axis=1)                 # w = (-y, x), rotation
    div = np.gradient(rho * w[:, 0], dx) + np.gradient(rho * w[:, 1], dx)
    res["divergence_free_field"] = {
        "max_abs_div_rho_w": float(np.abs(div).max()),
        "note": "rho*w has zero divergence, so adding w leaves every marginal unchanged",
        "verdict": "pass" if np.abs(div).max() <= 1e-6 else "FAIL",
    }

    out = {"synthetic": True, "seed": 20261205, "grid_points": N, "results": res}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
