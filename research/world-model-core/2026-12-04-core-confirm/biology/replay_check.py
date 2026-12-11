"""Compare all rerun arrays and the inference entry point on held-out real clones."""
import json
from pathlib import Path

import numpy as np

from clone_state import CloneFateState
import forecast as fc
from triples import templates


def audit():
    config=json.loads(Path("scores.json").read_text())
    count=0
    err=0.
    pair_err=0.
    verified=0
    for fp in list(Path(".").glob("*-pred.npz"))+list(Path(".").glob("*-triple.npz")):
        a=np.load(fp)
        b=np.load(Path("replay")/fp)
        assert a.files==b.files
        for k in a:
            count+=1
            if a[k].dtype.kind in "ifu":
                err=max(err,float(np.abs(a[k]-b[k]).max()))
            else:
                assert np.array_equal(a[k],b[k])
        if not fp.name.endswith("-pred.npz"):
            continue
        name=fp.name[:-9]
        _,y,split,_,_=fc.load(name)
        f,w=templates(y[split!="test"],*config[name]["config"]["balanced fate cloud"])
        for p,q in zip(a["p"],a["balanced fate cloud"]):
            state=CloneFateState.from_pair_reference(p,f,w)
            pair_err=max(pair_err,float(abs(state.pair()-q).max()),float(abs(state.marginal()-p).max()))
            verified+=1
        if name=="CellTag":
            draw=state.sample(7,40000,np.random.default_rng(713))
            assert (draw.sum(1)==7).all()
            est=(draw.T@draw-np.diag(draw.sum(0)))/(len(draw)*7*6)
            mc=float(abs(est-state.pair()).max())
    assert err==0 and pair_err<1e-6 and mc<.01
    return {"arrays_replayed":count,"max_diff":err,"actual_heldout_states":verified,
            "state_moment_max_error":pair_err,"empirical_pair_error_40000_seven_descendant_draws":mc}


if __name__=="__main__":
    Path("replay.json").write_text(json.dumps(audit(),indent=2))
