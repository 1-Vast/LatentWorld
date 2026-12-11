"""Read fixed remote sources, keeping folds separate before any model fitting."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

SOURCE=Path("/root/autodl-tmp/lcw_three_tests_20261202a")
sys.path.insert(0,str(SOURCE))
from run import read


@dataclass
class Panel:
    key:str
    fit:np.ndarray
    test:np.ndarray
    group:np.ndarray
    times:np.ndarray


def panels():
    for name in ("cuomo","jerber"):
        train,x,g,t,_=read(name,"test")
        yield Panel(name,train,x,g,t)
    with np.load(SOURCE/"wot.npz") as f:
        for c in ("Dox","2i","serum"):
            def ix(b):
                v=np.flatnonzero((f["condition"]==c)&(f["batch"]==b))
                return v[np.argsort(f["days"][v])]
            a,b=ix("C1"),ix("C2")
            assert np.array_equal(f["days"][a],f["days"][b])
            yield Panel("wot_"+c,f["x"][None,a],f["x"][None,b],np.array(["C2"]),f["days"][a])
    with np.load(SOURCE/"multiome.npz") as f:
        x=f["x"].mean(2)
        for i,donor in enumerate(f["donor"]):
            mask=np.arange(len(x))!=i
            sel=np.argsort(-x[mask,0].mean(0),kind="stable")[:128]
            yield Panel("hspc_"+str(donor),x[mask][:,:,sel],x[[i]][:,:,sel],np.array([str(donor)]),f["days"])
    with np.load(SOURCE/"larry.npz") as f:
        for k,a in enumerate(f["arms"]):
            ix=[0,1+k,3+k];ok=(f["count"][:,ix]>0).all(1)
            tr=ok&(f["split"]=="train");te=ok&(f["split"]=="test")
            yield Panel("larry_"+str(a),f["x"][tr][:,ix],f["x"][te][:,ix],f["clone"][te],np.array([0.,2.,4.]))
