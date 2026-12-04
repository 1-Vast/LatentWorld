"""Numerical support-function and published-panel label reprobe."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from probe import SOURCE,ridge


def check(root):
    original=json.loads(Path("/root/autodl-tmp/lcw_chla_readout100_20261204/vdc3.json").read_text())
    res=json.loads((root/"results.json").read_text())
    rows=json.loads((root/"per_query.json").read_text())
    diffs=[abs(v-original["measured_margins"][g]) for g,v in res["truth"].items()]
    e=pickle.load(open(SOURCE,"rb"))
    idx=np.flatnonzero(e.paired & (np.array(e.stage)=="vdc3"));ids=np.array(e.ids)[idx]
    x=e.start[idx].astype(float);m=e.mid[idx].astype(float)
    eps=[]; coverage=0; records=0
    for row in rows:
        model=np.load(root/f"weights-{row['fold']}.npz")
        t=np.flatnonzero(ids==row["origin"]).item();g=model["index"];c=model["beta"];base=model["base"].item()
        z=(m[t,g]-x[t,g]-model["reference"])/model["scale"]
        h=ridge(model["origin_train"],model["innovation_train"],x[t:t+1,g]/model["origin_scale"])[0][0]
        radius=row["radius"];name=row["method"]
        if name=="ball":
            out=base+h@c; values=[out-radius*np.linalg.norm(c),out+radius*np.linalg.norm(c)]
        else:
            q=(h if name=="proxy" else z)[:8];length=np.linalg.norm(q);q=q/length
            center=h[:8]@q
            rr=radius**2-np.sum((h[:8]-center*q)**2)
            lo=max(0.,center-np.sqrt(max(rr,0)));hi=center+np.sqrt(max(rr,0))
            assert rr>=0 and lo<=hi
            if name=="measured_scale":
                assert lo<=length<=hi
                lo=hi=length
            def fn(s,sign):
                return sign*(base+h[8:]@c[8:]+(c[:8]@q)*s)+np.linalg.norm(c[8:])*np.sqrt(max(0.,rr-(s-center)**2))
            values=[]
            for sign in (-1,1):
                candidates=[fn(lo,sign),fn(hi,sign)]
                if hi>lo:
                    fit=minimize_scalar(lambda a:-fn(a,sign),bounds=(lo,hi),method="bounded",options={"xatol":1e-13})
                    candidates.append(-fit.fun)
                values.append(sign*max(candidates))
        eps.extend(np.abs(np.array(values)-row["interval"]))
        if row["feasible_true"]:
            assert values[0]-1e-8 <= base+c@z <= values[1]+1e-8
            coverage+=1
        records+=1
    assert max(diffs)<1e-8 and max(eps)<1e-7
    (root/"verification.json").write_text(json.dumps({"query_conditions":records,"independent_bound_endpoints":len(eps),
            "max_bound_error":float(max(eps)),"true_state_in_set_tests":coverage,"max_margin_source_error":max(diffs)},indent=2))


if __name__=="__main__":
    check(Path(sys.argv[1]))
