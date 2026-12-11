"""Reproduce exact, partial, reversed and failed two-step rankings from training rows."""
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sympy as sp

from contrast import Quadratic, exact_unrestricted, interval, verify_ball_lower
from identified import IdentifiedTwoStep


def run():
    # f(z,u)=a z + b u + c u z. No free natural intercept, and every remaining
    # coefficient is estimated from the training rows or retained as ambiguous.
    mask = np.array([[[False,True]], [[True,True]]])
    model = IdentifiedTwoStep([[0],[1]], [[1],[1]], [[-1],[-1]], mask)
    half = sp.Rational(1,2)
    schedules = list(itertools.product((0,half,1), repeat=2))
    sequences = {s: [[x] for x in s] for s in schedules}
    individual = {s: model.terminal([1], sequences[s], [1]) for s in schedules}
    ranges = {s: exact_unrestricted(var, model.parameters) for s,var in individual.items()}
    counts = Counter()
    pairs = []
    for a,b in itertools.combinations(schedules,2):
        d,(lo,hi) = model.compare([1], sequences[a], sequences[b], [1])
        separate_lo, separate_hi = ranges[a][0]-ranges[b][1], ranges[a][1]-ranges[b][0]
        verdict = "strict" if lo>0 or hi<0 else "tied" if lo==hi==0 else "can_reverse" if lo<0<hi else "weak"
        separate_strict = bool(separate_lo>0 or separate_hi<0)
        counts[verdict] += 1
        counts["separate_strict"] += int(separate_strict)
        pairs.append({"schedule_a":str(a), "schedule_b":str(b), "difference":str(d),
                      "sharp":[str(lo),str(hi)], "verdict":verdict, "separate_strict":separate_strict})
    p,(lo,hi) = model.compare([1],sequences[(0,0)],sequences[(1,half)],[1])
    assert (lo,hi)==(sp.Rational(7,16),sp.oo)
    # An unmeasured structural assumption changes the finding. Let the natural
    # intercept vary while matching those exact same training data.
    expanded = IdentifiedTwoStep([[0],[1]],[[1],[1]],[[-1],[-1]],np.ones_like(mask))
    expr, expanded_range = expanded.compare([1],sequences[(0,0)],sequences[(1,half)],[1])
    assert expanded_range == (-sp.oo,sp.oo)
    # One actual extra reference state at zero is sufficient to constrain
    # that intercept. Compare with an uninformative duplicate training row.
    repaired = IdentifiedTwoStep([[0],[1],[0]],[[1],[1],[0]],[[-1],[-1],[0]],np.ones_like(mask))
    assert repaired.compare([1],sequences[(0,0)],sequences[(1,half)],[1])[1] == (lo,hi)
    duplicate = IdentifiedTwoStep([[0],[1],[0]],[[1],[1],[1]],[[-1],[-1],[-1]],np.ones_like(mask))
    assert duplicate.compare([1],sequences[(0,0)],sequences[(1,half)],[1])[1] == expanded_range
    # Independent review found eigenvalue truncation could falsely certify a
    # positive margin. Exact PSD validation rejects that claim.
    bad = Quadratic(.15,np.array([1.,0.]),np.diag([1.,1e16]))
    (bad_low,_),_ = interval(bad,1.)
    assert abs(bad_low+.1)<1e-13 and not verify_ball_lower(bad,1,0,0)
    q = Quadratic(.5,np.array([.5]),np.array([[1.]]))
    assert verify_ball_lower(q,2,sp.Rational(7,16),0)
    # Fit and compare known reference observations (a=0,1) plus the mirrored
    # training problem whose positive interval is a negative preference.
    witnesses = {str(a):str(p.subs(model.parameters[0],a)) for a in [-2,half,2]}
    return {"training_rows":[[0,1,-1],[1,1,-1]],"ranks":model.ranks,"parameters":list(map(str,model.parameters)),
            "absolute_ranges":{str(s):list(map(str,ranges[s])) for s in schedules},
            "pair_counts":dict(counts),"pairs":pairs,"robust_example":{"polynomial":str(p),"sharp":[str(lo),str(hi)],
            "witness_values_in_free_parameter":witnesses},"unknown_intercept":{"expression":str(expr),
            "sharp":list(map(str,expanded_range))},"zero_state_control_repaired":[str(lo),str(hi)],
            "duplicate_control_sharp":list(map(str,expanded_range)),"ill_conditioned_lower":bad_low}


if __name__=="__main__":
    r=run()
    Path(__file__).with_name("exact-results.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    print(r["pair_counts"],r["robust_example"],r["unknown_intercept"])
