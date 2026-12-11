"""Compare the independent fresh run including every fitted array."""
import json
import pickle
import sys
from pathlib import Path
import numpy as np


def compare(a,b,counter):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:compare(a[key],b[key],counter)
    elif isinstance(a,np.ndarray):
        assert a.shape==b.shape and a.dtype==b.dtype
        error=np.max(np.abs(a.astype(float)-b.astype(float)),initial=0.)
        counter["arrays"]+=1
        counter["max_abs_difference"]=max(counter["max_abs_difference"],float(error))
        assert error<1e-12
    else:
        assert a==b


root=Path(sys.argv[1])
out={}
for name in ("chla","a673"):
    primary=root/"primary"/name
    replay=root/"replay"/name
    result=dict(arrays=0,max_abs_difference=0.,weight_files=0)
    for p in sorted(primary.glob("fold-*.pkl")):
        compare(pickle.load(p.open("rb")),pickle.load((replay/p.name).open("rb")),result)
        result["weight_files"]+=1
    with np.load(primary/"predictions.npz") as f,np.load(replay/"predictions.npz") as g:
        compare(dict(f),dict(g),result)
    result["summary_byte_identical"]=(primary/"summary.json").read_bytes()==(replay/"summary.json").read_bytes()
    out[name]=result
(root/"replay.json").write_text(json.dumps(out,indent=2))
print(out)
