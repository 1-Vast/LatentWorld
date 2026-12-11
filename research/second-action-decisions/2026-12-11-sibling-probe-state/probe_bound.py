"""Best-case affine observability across the recorded technical ranges."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from rank_audit import observable
from rectangles import SUFFIXES, read_assay


def best_residual(probes, target):
    n, k, _ = probes.shape
    best = np.inf
    winning = None
    for sign in product((-1, 1), repeat=k):
        shape = probes * np.array(sign)[None, :, None]
        lo, hi = shape.min(axis=-1), shape.max(axis=-1)
        inequalities = np.concatenate([
            np.column_stack([np.ones(n), lo, -np.ones(n)]),
            np.column_stack([-np.ones(n), -hi, -np.ones(n)]),
        ], axis=0)
        upper = np.concatenate([target[:, 1], -target[:, 0]])
        fit = linprog(np.r_[np.zeros(k+1), 1], A_ub=inequalities, b_ub=upper,
                      bounds=[(None, None)] + [(0, None)] * (k+1), method="highs")
        assert fit.success, fit.message
        violation = inequalities @ fit.x - upper
        assert np.max(violation) < 1e-7
        if fit.fun < best:
            best = fit.fun
            winning = [float(fit.x[0]), (np.array(sign) * fit.x[1:-1]).tolist()]
    return {"gap": float(best), "witness_coefficients": winning, "orthants": 2 ** k}


def measure(end, scale):
    table = observable(end, scale)[:, :, [0, 2]]
    menus = [(1, 0), (2, 0), (3, 0), (1, 2), (2, 2), (3, 2)]
    targets = [m for m in SUFFIXES if m[1] in (5, 10)]
    result = {}
    for n in (0, 1, 2, 3, 6):
        probes = [SUFFIXES.index(m) for m in menus[:n]]
        result[str(n)] = {f"{a}_{b}": best_residual(table[:, probes], table[:, SUFFIXES.index((a, b))])
                          for a, b in targets}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("workbook", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    _, final = read_assay(args.workbook)
    findings = {scale: measure(final, scale) for scale in ("raw_per_10000", "vehicle_normalized")}
    args.out.write_text(json.dumps(findings, indent=2) + "\n")


if __name__ == "__main__":
    main()
