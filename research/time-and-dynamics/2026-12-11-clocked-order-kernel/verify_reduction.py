"""Rebuild fitted reduced-state forecasts without the realization/rollout code."""

import json
from pathlib import Path
import sys

import numpy as np


def test(ordered,reduced):
    largest=0.
    checked=0
    for file in sorted(ordered.glob("irregular_order_min*.npz")):
        with np.load(file,allow_pickle=False) as source, np.load(reduced/file.name,allow_pickle=False) as target:
            times=source["time"]
            ison=np.flatnonzero(source["light"])
            U=np.zeros((len(times),4))
            for t in ison:
                past=ison[ison<t]
                delay=t-past
                U[t]=np.r_[1.,np.exp(-delay[:,None]/[4.,12.,35.]).sum(0)]
            measurement_tags=[x.removesuffix("clock") for x in source.files if x.endswith("_clock")]
            for rank in (2,4,6,8):
                A,B,C,D=[target[f"rank{rank}_{m}"] for m in ("A","B","C","D")]
                assert np.max(np.abs(np.linalg.eigvals(A)))<1
                forward=np.zeros(len(U))
                # Explicit pulse convolution via powers and a direct first tap.
                for t in ison:
                    forward[t]+=D@U[t]
                    state=B@U[t]
                    for m in range(t+1,len(U)):
                        forward[m]+=C@state
                        state=A@state
                for name in measurement_tags:
                    indices=np.searchsorted(times,source[name+"clock"])
                    b=indices[:,-11]
                    legs=forward[indices[:,-9:]]-forward[b,None]
                    target_key=name+f"state_{rank}_plus_3_history"
                    err=float(np.max(np.abs((legs[0]-legs[1])-target[target_key])))
                    largest=max(largest,err)
                    checked+=1
    assert checked==64 and largest<1e-10
    return dict(checked_strict_order_forecasts=checked,max_difference=largest)


if __name__=="__main__":
    print(json.dumps(test(*(Path(p) for p in sys.argv[1:3])),indent=2)+"\n")
