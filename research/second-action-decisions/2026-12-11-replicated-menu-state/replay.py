"""Rebuild decisions from cached cut states and enumerate all range corners."""

from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, logsumexp

from composition import TIMES, schedules
from policy import COMPARISONS
from support import read_panel


def full_budget(source, result):
    panel = read_panel(source)
    rows = json.loads((result/"complete.json").read_text())
    weights = json.loads((result/"weights.json").read_text())
    nforecast = ninterval = nscore = 0
    maximum = 0.
    for r in rows:
        mass, area, _, _ = panel[r["line"]]
        i, routes, slot = r["mix"], r["routes"], r["slot"]
        calc = []
        for route in routes:
            arm = []
            for s in range(3):
                if slot == s:
                    continue
                a,b=mass[[4,8],route,i,s]
                arm.append([np.log(b.sum())-np.log(a.sum()),
                    np.log(area[8,route,i,s])-np.log(area[4,route,i,s]),
                    np.log(b[1])-np.log(a[1])])
            calc.append(arm)
        whole_y = np.stack(calc)
        maximum = max(maximum,float(np.max(np.abs(whole_y.mean(1)-np.asarray(r["actual"])))))
        mode_params = weights[f'{r["line"]}_{i}']
        for name,m in r["paths"].items():
            arrays = np.asarray(m)
            mode = name if name in ("snapshot","age") else "feedback"
            if name in ("fixed","direct","observed_direct"):
                mode = "constant" if name=="fixed" else "direct"
            for k, route in enumerate(routes):
                plan = schedules()[route]
                state = arrays[k,0].copy()
                history = state.copy()
                for j in range(4,8):
                    a, b, action=TIMES[j],TIMES[j+1],plan[j//2]
                    if mode=="direct":
                        state += np.asarray(mode_params["direct"])[j,action]
                    else:
                        intercept, coef=np.asarray(mode_params["feedback" if mode=="snapshot" else mode])[action]
                        if mode=="age":
                            duration=b-a
                            state += duration*(intercept+coef*((b+a)/56-.5))
                        elif mode=="constant":
                            state += (b-a)*intercept
                        elif mode=="snapshot":
                            if j%2==0:
                                context=expit(state[1]-state[0])-.5
                            state += (b-a)*(intercept+coef*context)
                        else:
                            rhs=lambda _, z: intercept+coef*(expit(z[1]-z[0])-.5)
                            state=solve_ivp(rhs,(a,b),state,rtol=1e-8,atol=1e-9).y[:,-1]
                maximum=max(maximum,float(np.max(np.abs(state-arrays[k,-1]))))
                prediction=logsumexp(state)-logsumexp(history)
                maximum=max(maximum,abs(prediction-r["predictions"][name][k]))
                nforecast+=1
        for a, b in COMPARISONS:
            j=COMPARISONS.index((a,b))
            change=np.array(r["decisions"][a])-np.array(r["decisions"][b])
            seen=np.array([change@whole_y[np.arange(len(routes)), idx] for idx in product((0,1), repeat=len(routes))])
            maximum=max(maximum,float(np.max(np.abs(seen.min(0)-np.array(r["interval_lower"])[j]))),
                        float(np.max(np.abs(seen.max(0)-np.array(r["interval_upper"])[j]))))
            ninterval+=1
        for key in r["predictions"]:
            end=np.array(r["predictions"][key])
            decision=np.isclose(end,end.min(),rtol=0,atol=1e-10).astype(float)
            decision/=decision.sum()
            np.testing.assert_allclose(decision,r["decisions"][key],atol=1e-13,rtol=0)
            nscore+=1
    assert maximum < 1e-10
    return dict(rotation_rows=len(rows), continuation_endpoints=nforecast,
                decision_weights=nscore, paired_ranges=ninterval, max_error=maximum)


if __name__ == "__main__":
    print(json.dumps(full_budget(*(Path(p) for p in sys.argv[1:])),indent=2,allow_nan=False))
