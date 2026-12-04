"""Restore each supplementary operator and check the empirical and worst-case bounds."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from experiment import DATA,Regressor
from bounded import bounded_basis


def verify(root,study):
    raw=dict(np.load(DATA/(study+".npz")))
    summary=json.loads((root/"bounded.json").read_text())[study]
    num=0;max_delta=0;max_bound_residual=0
    for f in range(5):
        archive=np.load(root/"bounded"/f"{study}-{f}.npz")
        te=archive["test"]
        with (root/"strong"/f"{study}-{f}-weights.pkl").open("rb") as reader:
            fit,_,mode=pickle.load(reader)
        x=raw["full"][te,0]
        d,h,end=np.split(fit["head"](x),3,axis=1)
        b=end if mode=="direct_raw" else x+d
        h=h-fit["common"];j=fit["matrix"]
        inv=np.linalg.pinv(j,rcond=1e-8)
        export={}
        for name,k in (("single",1.),("band2",2.),("band4",4.),("free",np.inf),("clip2",np.inf)):
            r=summary["diagnostics"][f][name]["rank"]
            v=bounded_basis(j,fit["train_oof_s"],fit["train_oof_e"],fit["train_groups"],k)[:,:r]
            export[name]=v
        path=root/"bounded"/f"{study}-{f}-bases.npz"
        np.savez_compressed(path,**export)
        with np.load(path) as checkpoint:
            for name,k in (("single",1.),("band2",2.),("band4",4.),("free",np.inf),("clip2",np.inf)):
                v=checkpoint[name]
                lifted=j@v@(v.T@inv)
                delta=(h@lifted)@j
                if np.isfinite(k):
                    max_bound_residual=max(max_bound_residual,np.linalg.norm(lifted,2)-k)
                if name=="clip2":
                    delta*=np.minimum(1,2*np.linalg.norm(h,axis=1)/np.maximum(np.linalg.norm(h@lifted,axis=1),1e-12))[:,None]
                max_delta=max(max_delta,np.max(np.abs(b+delta-archive[name])))
                num+=len(te)
    assert max_delta<1e-8 and max_bound_residual<1e-8
    return dict(stored_states=num,endpoint_max=float(max_delta),bound_violation=float(max_bound_residual))


if __name__=="__main__":
    root=Path(sys.argv[1])
    (root/"bounded-verification.json").write_text(json.dumps({n:verify(root,n) for n in ("cuomo","jerber")},indent=2))
