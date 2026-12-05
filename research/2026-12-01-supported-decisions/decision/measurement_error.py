"""Sharp tolerance to two bounded training-output errors in the scalar fixture.

The inputs, zero-intercept support and shared mechanism are fixed. Only the
observed outputs of the two training transitions receive an error interval.
"""
import itertools
import json
from pathlib import Path

import sympy as sp


def run():
    a, e0, e1 = sp.symbols("a e0 e1", real=True)
    epsilon = sp.Symbol("epsilon", nonnegative=True)
    b = -1 + e0
    c = e1-e0-a

    def step(x, u):
        return a*x + b*u + c*u*x

    assert sp.expand(step(0, 1) + 1-e0) == 0
    assert sp.expand(step(1, 1) + 1-e1) == 0
    gap = sp.expand(step(step(1, 0), 0)-step(step(1, 1), sp.Rational(1, 2)))
    vertex, = sp.solve(sp.diff(gap, a), a)
    assert sp.diff(gap, a, 2) == 2
    at_vertex = sp.expand(gap.subs(a, vertex))
    assert sp.diff(at_vertex, e0, 2) == 0 and sp.diff(at_vertex, e1, 2) < 0
    corners = {(i,j): sp.expand(at_vertex.subs({e0: i*epsilon, e1: j*epsilon}))
               for i,j in itertools.product((-1,1), repeat=2)}
    lower = corners[1,-1]
    for value in corners.values():
        assert sp.expand(value-lower).is_nonnegative is True
    threshold, = sp.solve(lower, epsilon)
    assert threshold > 0
    return {"sharp_lower": str(lower), "threshold": str(threshold), "threshold_decimal": float(threshold),
            "attained_at": {"e0": "epsilon", "e1": "-epsilon", "a": str(vertex.subs(e1,-epsilon))},
            "checks": {str(r): str(lower.subs(epsilon, r))
                       for r in (0, sp.Rational(1,10), sp.Rational(1,4))}}


if __name__ == "__main__":
    result = run()
    Path(__file__).with_name("measurement-error.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(result)
