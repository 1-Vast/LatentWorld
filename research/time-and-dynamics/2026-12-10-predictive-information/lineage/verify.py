"""Rebuild matched risks directly from the source clone table and archived predictions."""
import json
import sys
from pathlib import Path

import numpy as np

out=Path(sys.argv[1]); source=Path("/root/autodl-tmp/lcw_state_law.6orkOt2q/clonal/groups.npz")
raw=np.load(source)
ids=[];groups=[];clones=[]
for name in sorted(set(raw["clone"])):
    ix=np.flatnonzero(raw["clone"]==name)
    if len(ix)==3:
        ix=ix[np.argsort(raw["time"][ix])]
        assert len(set(raw["well"][ix]))==1
        ids.append(ix);clones.append(name);groups.append(raw["exp"][ix[0]])
ids=np.stack(ids);groups=np.array(groups)
y=np.c_[raw["summary"][ids[:,-1],:7],raw["value"][ids[:,-1]]]
summary=json.loads((out/"summary.json").read_text())["folds"]
anchor=json.loads((out/"anchored.json").read_text())
errors=[]
for group in ("4","5","6"):
    test=np.flatnonzero(groups==group);truth=y[test]
    for prefix,stored in (("experiment",summary[group]),("anchored",anchor[group])):
        z=np.load(out/f"{prefix}_{group}.npz")
        risk=stored["risks"]
        assert np.array_equal(test,z["te" if prefix=="experiment" else "test"])
        if prefix=="experiment":
            assert np.array_equal(z["target"],truth)
        for k in risk:
            if k in z and z[k].shape==truth.shape:
                errors.append(abs(np.sum((z[k]-truth)**2)/truth.size-risk[k]))
        own,don=z["owner"],z["donor"]
        assert (own!=don).all()
        assert np.array_equal(raw["media"][ids[test[own],1]],raw["media"][ids[test[don],1]])
        assert np.array_equal(raw["time"][ids[test[own]]],raw["time"][ids[test[don]]])
        unique=np.unique(own)
        e=np.mean([np.mean(np.square(z["swap"][own==i]-truth[i])) for i in unique])
        errors.extend([abs(e-risk["E"]),abs(np.square(z["D"][unique]-truth[unique]).mean()-risk["D_matched"])])
        for k in ("D","F"):
            residual=(truth-z["B"]).ravel();step=(z[k]-z["B"]).ravel()
            dot=residual@step/step.size;energy=step@step/step.size
            errors.append(abs(2*dot-energy-(risk["B"]-risk[k])))
assert max(errors)<1.e-12
(out/"verification.json").write_text(json.dumps(dict(checks=len(errors),max_abs=float(max(errors)),
    source_clone_wells=len(ids),test_well_counts={g:int((groups==g).sum()) for g in summary},
    matched_protocol_and_distinct_wells=True),indent=1))
print(len(errors),max(errors))
