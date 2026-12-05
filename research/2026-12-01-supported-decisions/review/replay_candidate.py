"""Cross-check the live candidate without using its expansion or solver as the oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import sympy as sp

from independent_h2 import disk_extrema

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "decision"))
import contrast


def rollout(center, directions, parameter, initial, actions, readout):
    law = center + np.einsum("i,ijxy->jxy", parameter, directions)
    state = initial
    for action in actions:
        step = law[0].copy()
        for channel, strength in enumerate(action, start=1):
            step += strength * law[channel]
        state = step[:, 0] + step[:, 1:] @ state
    return float(readout @ state)


def compare_expansion():
    rng = np.random.default_rng(443557)
    max_error = 0.0
    comparisons = 0
    for dim in (1, 2, 4):
        for n_actions in (0, 1, 3):
            for rank in (0, 1, 2, 4):
                weights = rng.normal(size=(n_actions + 1, dim, dim + 1))
                directions = rng.normal(size=(rank, n_actions + 1, dim, dim + 1))
                initial, readout = rng.normal(size=(2, dim))
                a, b = rng.normal(size=(2, 2, n_actions))
                qa = contrast.polynomial(weights, directions, initial, a, readout)
                qb = contrast.polynomial(weights, directions, initial, b, readout)
                margin = contrast.difference(qa, qb)
                for v in rng.normal(size=(12, rank)):
                    ya = rollout(weights, directions, v, initial, a, readout)
                    yb = rollout(weights, directions, v, initial, b, readout)
                    max_error = max(max_error, abs(qa(v) - ya), abs(qb(v) - yb), abs(margin(v) - (ya - yb)))
                    comparisons += 3
    return {"checks": comparisons, "largest_absolute_error": max_error, "pass": max_error < 1e-8}


def bounded_disk_cases():
    fixtures = json.loads((base / "independent_h2.json").read_text(encoding="utf-8-sig"))
    examples = fixtures["twelve_shared_operator_comparisons"]["cases"].copy()
    examples.append(dict(fixtures["trust_region_hard_case"], c=0))
    rng = np.random.default_rng(116683)
    for _ in range(32):
        h = rng.normal(size=(2, 2))
        h += h.T.copy()
        b = rng.normal(size=2)
        c = float(rng.normal())
        lo, hi = disk_extrema(h, b, c)
        examples.append({"Q": h, "l": b, "c": c, "bounds": [lo[0], hi[0]]})
    worst = 0.0
    wnorm = 0.0
    for example in examples:
        objective = contrast.Quadratic(example["c"], np.array(example["l"]), np.array(example["Q"]))
        actual, witnesses = contrast.interval(objective, 1)
        worst = max(worst, float(np.max(np.abs(np.array(actual) - example["bounds"]))))
        wnorm = max(wnorm, *(float(np.linalg.norm(w)) for w in witnesses))
    return {"cases": len(examples), "max_bound_error": worst, "largest_witness_norm": wnorm,
            "pass": worst < 1e-9 and wnorm <= 1 + 1e-10}


def deterministic_settings():
    center = np.zeros((2, 1, 2))
    basis = np.zeros((1, 2, 1, 2))
    center[1, 0, 0] = -1
    basis[0, 0, 0, 1] = 1
    basis[0, 1, 0, 1] = -1
    x = np.array([1.0])
    aa, b, reverses = [np.array(v, dtype=float).reshape(2, 1) for v in ((0, 0), (1, .5), (1, 0))]
    pp = [contrast.polynomial(center, basis, x, scheme, x) for scheme in (aa, b, reverses)]
    out = []
    t, z = sp.symbols("t z", real=True)
    for i, expected, expr, ubounds in ((1, (7 / 16, 11 / 2), t**2 + t/2 + sp.Rational(1, 2), (sp.Rational(7, 16), sp.oo)),
                                       (2, (-.25, 6.), t**2 + t, (-sp.Rational(1, 4), sp.oo))):
        objective = contrast.difference(pp[0], pp[i])
        actual, witnesses = contrast.interval(objective, 2)
        unbounded = contrast.exact_unrestricted(expr, [t])
        reverse = contrast.exact_unrestricted(-expr, [t])
        out.append({"comparison": i, "bounds": actual, "witnesses": [w.tolist() for w in witnesses],
                    "unrestricted": [str(v) for v in unbounded],
                    "reversed_unrestricted": [str(v) for v in reverse],
                    "pass": bool(np.allclose(actual, expected) and unbounded == ubounds
                                 and reverse == (-ubounds[1], -ubounds[0]))})
    for name, expr, expected in (("indefinite", t*z, (-sp.oo, sp.oo)),
                                 ("free_linear", t*t+z+3, (-sp.oo, sp.oo)),
                                 ("semidefinite_with_linear_in_range", (t+z+2)**2+3, (sp.Integer(3), sp.oo)),
                                 ("negative_semidefinite", -(t+z+2)**2+7, (-sp.oo, sp.Integer(7))),
                                 ("constant", sp.Integer(5), (sp.Integer(5), sp.Integer(5)))):
        actual = contrast.exact_unrestricted(expr, [t, z])
        out.append({"case": name, "endpoints": [str(v) for v in actual], "pass": bool(actual == expected)})
    return out


def ill_conditioned_regression():
    h = np.diag([1., 1e16])
    objective = contrast.Quadratic(.15, np.array([1., 0.]), h)
    opposite = contrast.Quadratic(-.15, -objective.linear, -h)
    (lo, _), (x, _) = contrast.interval(objective, 1.)
    (_, reverse_hi), (_, reverse_x) = contrast.interval(opposite, 1.)
    independent_witness = np.array([-.5, 0.])
    expected = objective(independent_witness)
    return {"case": "strict-positive false certificate if a positive pole gap is erased",
            "observed_lower": lo, "witness": x.tolist(), "reversed_upper": reverse_hi,
            "reversed_witness": reverse_x.tolist(), "sharp_lower": expected,
            "disproving_witness": independent_witness.tolist(),
            "pass": bool(abs(lo - expected) < 1e-10 and abs(reverse_hi + expected) < 1e-10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    results = {"candidate_sha256": hashlib.sha256(Path(contrast.__file__).read_bytes()).hexdigest(),
               "expansion": compare_expansion(), "disk": bounded_disk_cases(),
               "analytic_schedule_and_unrestricted": deterministic_settings(), "regression": ill_conditioned_regression()}
    results["all_pass"] = (results["expansion"]["pass"] and results["disk"]["pass"] and results["regression"]["pass"]
                           and all(item["pass"] for item in results["analytic_schedule_and_unrestricted"]))
    arguments.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: results[key] for key in ("candidate_sha256", "expansion", "disk", "regression", "all_pass")}, indent=2))
    raise SystemExit(0 if results["all_pass"] else 1)
