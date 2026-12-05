"""Independent exact H=2 witnesses and a polynomial-root oracle for the disk."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy
import sympy as sp
from numpy.polynomial import Polynomial


def disk_extrema(quadratic, linear, constant):
    """Return attaining points for a + b·x + x'Hx on the unit disk in R²."""
    h = np.asarray(quadratic, dtype=float)
    b = np.asarray(linear, dtype=float)
    t = Polynomial([0, 1])
    denominator = 1 + t**2
    numerators = [1 - t**2, 2 * t]
    numerator = constant * denominator**2
    for i in range(2):
        numerator += b[i] * numerators[i] * denominator
        for j in range(2):
            numerator += h[i, j] * numerators[i] * numerators[j]
    derivative = numerator.deriv() * denominator - 2 * numerator * denominator.deriv()
    # For a constant circular boundary (-1, 0) also attains its value.
    coefficients = derivative.coef.copy()
    roundoff = np.finfo(float).eps * 64 * max(1.0, np.max(np.abs(numerator.coef)))
    coefficients[np.abs(coefficients) < roundoff] = 0
    candidates = [np.array([-1.0, 0.0])]
    for root in Polynomial(coefficients).roots():
        if abs(root.imag) < 1e-6:
            value = root.real
            candidates.append(np.array([f(value) / denominator(value) for f in numerators]))
    stationary = np.linalg.lstsq(2 * h, -b, rcond=None)[0]
    if np.linalg.norm(2 * h @ stationary + b) < 1e-10 and np.linalg.norm(stationary) <= 1:
        candidates.append(stationary)
    values = [float(constant + b @ x + x @ h @ x) for x in candidates]
    lower, upper = np.argmin(values), np.argmax(values)
    return (values[lower], candidates[lower]), (values[upper], candidates[upper])


def scalar_witness():
    a, b, c, x, u = sp.symbols("a b c x u", real=True)
    law = a * x + b * u + c * u * x
    observations = [law.subs({x: 0, u: 1}) + 1, law.subs({x: 1, u: 1}) + 1]
    solution = sp.solve(observations, (b, c))
    local = law.subs(solution)

    def trajectory(actions):
        state = sp.Integer(1)
        for action in actions:
            state = sp.expand(local.subs({x: state, u: action}))
        return state

    out_a = trajectory([0, 0])
    out_b = trajectory([1, sp.Rational(1, 2)])
    margin = sp.expand(out_a - out_b)
    assert margin == (a**2 + a / 2 + sp.Rational(1, 2))
    assert sp.simplify(margin - (a + sp.Rational(1, 4)) ** 2) == sp.Rational(7, 16)
    signed = [margin.subs(a, v) for v in (-2, 2, -sp.Rational(1, 4))]
    assert max(signed) == sp.Rational(11, 2)
    # Independently changing the true operator at each time point invalidates this conclusion.
    first, second = sp.symbols("a1 a2", real=True)
    switched = sp.expand(first * second + (second + 1) / 2)
    switched_corner_values = [switched.subs({first: i, second: j}) for i in (-2, 2) for j in (-2, 2)]
    assert min(switched_corner_values) == -sp.Rational(9, 2)
    return {
        "law": str(law),
        "fitted_constraint": {str(key): str(value) for key, value in solution.items()},
        "plans": [[0, 0], [1, 0.5]],
        "endpoints": [str(out_a), str(out_b)],
        "difference": str(margin),
        "global_sharp_interval": ["7/16", "+inf"],
        "a_in_minus2_to_2_sharp_interval": [str(min(signed)), str(max(signed))],
        "bounded_independent_endpoint_difference": ["-1/2", "11/2"],
        "bounded_switching_step_params_difference": [str(min(switched_corner_values)), str(max(switched_corner_values))],
        "minimizer": "-1/4",
    }


def symbolic_ellipse_cases():
    """Build vector-valued bilinear rollouts by symbolic expansion, with a shared 2D parameter."""
    p, q = sp.symbols("p q")
    rng = np.random.default_rng(271828)

    def matrix(shape):
        return sp.Matrix(rng.integers(-2, 3, shape).tolist())

    def affine_family(shape):
        return matrix(shape) + matrix(shape) * p + matrix(shape) * q

    out = []
    max_witness_residual = 0.0
    max_grid_gap = 0.0
    radii = np.linspace(0, 1, 40)
    angles = np.linspace(0, 2 * math.pi, 1201)
    grid = np.column_stack(
        [np.outer(radii, np.cos(angles)).ravel(), np.outer(radii, np.sin(angles)).ravel()]
    )
    for seed_index in range(12):
        f, mod = affine_family((2, 2)), affine_family((2, 2))
        d, bias = affine_family((2, 1)), affine_family((2, 1))
        init, readout = matrix((2, 1)), matrix((2, 1))

        def run(actions):
            state = init
            for action in actions:
                state = (f + action * mod) * state + d * action + bias
            return (readout.T * state)[0]

        policy_a = (sp.Rational(-1, 2), 1)
        policy_b = (1, sp.Rational(1, 2))
        diff = sp.Poly(run(policy_a) - run(policy_b), p, q)
        assert diff.total_degree() <= 2
        h = np.array([[diff.coeff_monomial(p**2), diff.coeff_monomial(p * q) / 2],
                      [diff.coeff_monomial(p * q) / 2, diff.coeff_monomial(q**2)]], dtype=float)
        b = np.array([diff.coeff_monomial(p), diff.coeff_monomial(q)], dtype=float)
        constant = float(diff.coeff_monomial(1))
        (lower, xmin), (upper, xmax) = disk_extrema(h, b, constant)
        grid_values = constant + grid @ b + np.einsum("ni,ij,nj->n", grid, h, grid)
        assert grid_values.min() >= lower - 1e-9 and grid_values.max() <= upper + 1e-9
        max_grid_gap = max(max_grid_gap, float(grid_values.min() - lower), float(upper - grid_values.max()))
        fn = sp.lambdify((p, q), diff.as_expr())
        max_witness_residual = max(max_witness_residual, abs(fn(*xmin) - lower), abs(fn(*xmax) - upper))
        out.append({"case": seed_index, "Q": h.tolist(), "l": b.tolist(), "c": constant,
                    "bounds": [lower, upper], "argmin": xmin.tolist(), "argmax": xmax.tolist()})
    return {"cases": out, "grid_points_per_case": int(len(grid)), "largest_grid_shortfall": max_grid_gap,
            "largest_symbolic_witness_residual": max_witness_residual}


def hard_case():
    h = np.diag([-2.0, 1.0])
    b = np.array([0.0, -1.0])
    (lower, xmin), (upper, xmax) = disk_extrema(h, b, 0.0)
    assert abs(lower + 25 / 12) < 1e-10 and abs(upper - 2) < 1e-10
    return {"Q": h.tolist(), "l": b.tolist(), "bounds": [lower, upper],
            "minimizer": xmin.tolist(), "maximizer": xmax.tolist()}


if __name__ == "__main__":
    import sys
    path = Path(__file__)
    result = {
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "sympy": sp.__version__},
        "analytic_witness": scalar_witness(),
        "trust_region_hard_case": hard_case(),
        "twelve_shared_operator_comparisons": symbolic_ellipse_cases(),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
