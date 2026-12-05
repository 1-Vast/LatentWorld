"""Check the exact deployment entry point using a fractional scalar oracle."""
from collections import Counter
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import sympy as sp

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "decision"))
from contrast import difference, polynomial, verify_ball_lower
from identified import IdentifiedTwoStep


def coeffs(schedule):
    u, v = schedule
    # Direct composition of x_next=(1-u)*a*x-u at x0=1.
    return ((1 - v) * (1 - u), -(1 - v) * u, -v)


def limits(abc):
    a, b, c = abc
    if a:
        vertex = c - b*b / (4*a)
        return (vertex, sp.oo) if a > 0 else (-sp.oo, vertex)
    return (-sp.oo, sp.oo) if b else (c, c)


def two_actions(raw):
    return [[sp.Rational(v.numerator, v.denominator)] for v in raw]


def all_pairs():
    allowed = [Fraction(0), Fraction(1, 2), Fraction(1)]
    schedules = list(itertools.product(allowed, repeat=2))
    mask = np.array([[[False, True]], [[True, True]]])
    model = IdentifiedTwoStep([[0], [1]], [[1], [1]], [[-1], [-1]], mask)
    fitteda = model.blocks[0][0, 1]
    assert len(model.parameters) == 1 and fitteda in (-model.parameters[0], model.parameters[0])
    assert model.blocks[1][0, 0] == -1 and model.blocks[1][0, 1] == -fitteda
    counts = Counter()
    report = []
    for s, t in itertools.combinations(schedules, 2):
        coefs = [x-y for x, y in zip(coeffs(s), coeffs(t))]
        expected = limits(coefs)
        d, reported = model.compare([1], two_actions(s), two_actions(t), [1])
        assert reported == expected
        assert sp.expand(d - (coefs[0]*fitteda**2 + coefs[1]*fitteda + coefs[2])) == 0
        individual_a, individual_b = limits(coeffs(s)), limits(coeffs(t))
        separate = (individual_a[0] - individual_b[1], individual_a[1] - individual_b[0])
        if expected[0] > 0 or expected[1] < 0:
            label = "strict"
        elif expected[0] == 0 and expected[1] == 0:
            label = "tied"
        elif expected[0] < 0 < expected[1]:
            label = "can_reverse"
        else:
            label = "weak"
        counts[label] += 1
        counts["separate_strict"] += int(bool(separate[0] > 0 or separate[1] < 0))
        report.append({"left": list(map(str, s)), "right": list(map(str, t)),
                       "a2_a_1": list(map(str, coefs)), "range": list(map(str, expected)),
                       "separate": list(map(str, separate)), "decision": label})
    return {"counts": dict(counts), "total": len(report), "pairs": report}


def select_by_regret():
    candidates = list(itertools.product((Fraction(0), Fraction(1, 2), Fraction(1)), repeat=2))
    utility = {s: coeffs(s) for s in candidates}
    joint, separate = {}, {}
    attainment = {}
    joint_rivals = {}
    for candidate in candidates:
        regrets = {}
        independent_highs = [0]
        for rival in candidates:
            advantage = [p - q for p, q in zip(utility[rival], utility[candidate])]
            regrets[rival] = limits(advantage)[1]
            if candidate != rival:
                independent_highs.append(limits(utility[rival])[1] - limits(utility[candidate])[0])
        joint[candidate] = max(regrets.values())
        joint_rivals[candidate] = [r for r in candidates if regrets[r] == joint[candidate]]
        separate[candidate] = max(independent_highs)
        if joint[candidate] != sp.oo:
            rival, = joint_rivals[candidate]
            a, b, c = [p - q for p, q in zip(utility[rival], utility[candidate])]
            witness = -b / (2*a)
            assert a < 0 and a*witness**2 + b*witness + c == joint[candidate]
            attainment[candidate] = {"rival": list(map(str, rival)), "true_a": str(witness),
                                     "candidate_value": str(sum(val*witness**e for val, e in zip(utility[candidate], (2, 1, 0)))),
                                     "rival_value": str(sum(val*witness**e for val, e in zip(utility[rival], (2, 1, 0))))}
    chosen, = [s for s in candidates if joint[s] == min(joint.values())]
    assert joint[chosen] == Fraction(1, 4) and chosen == (0, 0)
    assert sum(r == sp.oo for r in joint.values()) == 8 and all(r == sp.oo for r in separate.values())

    # Independently computed above. Compare the deployment procedure only after completing the oracle.
    from selection import run as deployed_selection
    deployed = {row["schedule"]: row for row in deployed_selection()["schedules"]}
    for s in candidates:
        label = str(tuple(map(sp.Rational, s)))
        assert deployed[label]["worst_regret"] == str(joint[s])
        assert deployed[label]["separate_upper"] == str(separate[s])
        assert deployed[label]["worst_rivals"] == [str(tuple(map(sp.Rational, rival))) for rival in joint_rivals[s]]
    return {"optimal": list(map(str, chosen)), "worst_case_regret": str(joint[chosen]),
            "attaining_witness": attainment[chosen],
            "by_schedule": [{"schedule": list(map(str, s)), "sharp": str(joint[s]), "separate": str(separate[s])}
                            for s in candidates], "compared_to_deployment": len(deployed)}


def bounded_output_errors():
    a, e0, e1 = sp.symbols("a e0 e1", real=True)
    tolerance = sp.Symbol("epsilon", nonnegative=True)
    y0, y1 = e0-1, e1-1
    # Direct control and treated slopes are a and y1-y0, respectively.
    endpoint_b = ((a + y1 - y0)*y1 + y0) / 2
    gap = a*a - endpoint_b
    minimized = -y1*y1/16 - ((y1-y0)*y1 + y0)/2
    assert sp.expand(gap - (a-y1/4)**2 - minimized) == 0
    expected_form = (7+10*e1-16*e0+8*e0*e1-9*e1**2)/16
    assert sp.expand(minimized - expected_form) == 0
    corners = {}
    sharp = (7-26*tolerance-17*tolerance**2)/16
    for s0, s1 in itertools.product((-1, 1), repeat=2):
        minimum = sp.expand(expected_form.subs({e0:s0*tolerance, e1:s1*tolerance}))
        margin = sp.expand(minimum - sharp)
        assert all(val >= 0 for val in sp.Poly(margin, tolerance).all_coeffs())
        corners[str((s0,s1))] = str(minimum)
    threshold = (12*sp.sqrt(2) - 13)/17
    assert sp.simplify(sharp.subs(tolerance, threshold)) == 0
    witness_a = -(1+tolerance)/4
    witness_b = -1+tolerance
    witness_c = (1-7*tolerance)/4
    assert sp.expand(witness_a+witness_b+witness_c - (-1-tolerance)) == 0
    assert sp.expand(gap.subs({a:witness_a, e0:tolerance, e1:-tolerance}) - sharp) == 0
    numeric = {}
    for e in (sp.Integer(0), sp.Rational(1,10), sp.Rational(1,4)):
        numeric[str(e)] = str(sharp.subs(tolerance, e))
    from measurement_error import run as deployed_rule
    deployed = deployed_rule()
    assert sp.simplify(sp.sympify(deployed["threshold"]) - threshold) == 0
    assert sp.expand(sp.sympify(deployed["sharp_lower"], locals={"epsilon": tolerance}) - sharp) == 0
    return {"global_lower": str(sharp), "corner_minima": corners, "threshold": str(threshold),
            "threshold_decimal": float(threshold), "attaining_coefficients_abc": list(map(str, (witness_a, witness_b, witness_c))),
            "attaining_errors": ["epsilon", "-epsilon"], "values_at_fractional_tolerances": numeric}


def hidden_intercept():
    mask = np.ones((2, 1, 2), dtype=bool)
    training = ([[0], [1]], [[1], [1]], [[-1], [-1]])
    model = IdentifiedTwoStep(*training, mask)
    act_a, act_b = [[0], [0]], [[1], [sp.Rational(1, 2)]]
    delta, bounds = model.compare([1], act_a, act_b, [1])
    intercept, slope = model.blocks[0]
    # Under a free natural intercept h the valid family is (1-u)*(a*x+h)-u.
    expected = slope**2 + slope/2 + sp.Rational(1, 2) + intercept*(slope+sp.Rational(1, 2))
    assert sp.expand(delta - expected) == 0 and bounds == (-sp.oo, sp.oo)
    witnesses = []
    for h in (-3, 1):
        a = 0
        def f(x, u):
            return (1-u)*(a*x + h) - u
        data = [f(0, 1), f(1, 1)]
        ya = f(f(1, 0), 0)
        yb = f(f(1, 1), Fraction(1, 2))
        witnesses.append({"h": h, "a": a, "training": data, "A": str(ya), "B": str(yb),
                          "difference": str(ya-yb)})
    informative = IdentifiedTwoStep([[0], [1], [0]], [[1], [1], [0]], [[-1], [-1], [0]], mask)
    duplicate = IdentifiedTwoStep([[0], [1], [0]], [[1], [1], [1]], [[-1], [-1], [-1]], mask)
    repaired = informative.compare([1], act_a, act_b, [1])[1]
    duplicate_range = duplicate.compare([1], act_a, act_b, [1])[1]
    assert repaired == (sp.Rational(7, 16), sp.oo) and duplicate_range == bounds
    return {"free_intercept_inf_sup": list(map(str, bounds)), "witnesses": witnesses,
            "extra_f_0_0_equal_0": list(map(str, repaired)), "duplicate_f_0_1": list(map(str, duplicate_range))}


def numerical_reversal():
    b, d = 4503599627370202, 1501199875790067
    def f(x, u):
        return b + 4*x + u*(d+x)

    rows = [(0, 0), (1, 0), (0, 1), (1, 1)]
    observed = [[f(x, u)] for x, u in rows]
    model = IdentifiedTwoStep([[x] for x, _ in rows], [[u] for _, u in rows], observed, np.ones((2, 1, 2), bool))
    A, B = [[1], [0]], [[0], [1]]
    exact, bounds = model.compare([0], A, B, [1])
    hand = 3*d - b
    assert hand == exact == -1 and bounds == (-1, -1) and not model.parameters
    source = np.array([[[b, 4]], [[d, 1]]], dtype=float)
    empty = np.zeros((0, 2, 1, 2))
    qa, qb = [polynomial(source, empty, [0], schedule, [1]) for schedule in (A, B)]
    q = difference(qa, qb)
    verified = verify_ball_lower(q, 1, 1, 0)
    return {"training_rows": [[x, u, f(x, u)] for x, u in rows], "margin_in_integers": hand,
            "exact_deployment_bounds": list(map(int, bounds)), "rounded_margin": q.constant,
            "exact_plus_one_certificate_for_rounded_polynomial": verified,
            "input_coefficients_exact_in_binary64": all(int(float(n)) == n for n in (b, d, 4, 1))}


if __name__ == "__main__":
    results = {"source_sha256": {name: hashlib.sha256((here.parent / "decision" / name).read_bytes()).hexdigest()
                                 for name in ("identified.py", "contrast.py", "selection.py", "measurement_error.py")},
               "all_36": all_pairs(), "minimax_regret": select_by_regret(),
               "bounded_output_errors": bounded_output_errors(), "unknown_intercept": hidden_intercept(),
               "large_integers": numerical_reversal()}
    (here / "identified_replay.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_sha256": results["source_sha256"], "counts": results["all_36"]["counts"],
                      "minimax": results["minimax_regret"]["attaining_witness"],
                      "noise_threshold": results["bounded_output_errors"]["threshold_decimal"],
                      "intercept": results["unknown_intercept"], "large_integers": results["large_integers"]}, indent=2))
