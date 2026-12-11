"""Compare fitted results and reconstructed arrays in two clean output trees."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check(a,b):
    files=sorted(x.relative_to(a) for x in a.rglob("*") if x.is_file() and x.suffix in (".npz",".json"))
    arrays=0;records=0;max_err=0.
    for path in files:
        if path.suffix==".json":
            assert json.loads((a/path).read_bytes())==json.loads((b/path).read_bytes()),path
            records+=1
            continue
        with np.load(a/path) as left,np.load(b/path) as right:
            assert sorted(left.files)==sorted(right.files)
            for k in left.files:
                assert np.array_equal(left[k],right[k],equal_nan=True) if left[k].dtype.kind in "fc" else np.array_equal(left[k],right[k]),(path,k)
                arrays+=1
                if left[k].dtype.kind in "fi":
                    max_err=max(max_err,float(np.nanmax(np.abs(left[k]-right[k]))))
    return dict(files=len(files),arrays=arrays,json_records=records,max_array_delta=max_err)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary",type=Path);p.add_argument("repeat",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    r={name:check(a.primary/name,a.repeat/name) for name in ("results","coordinates")}
    r["sources"]={}
    for loc in ("/root/autodl-tmp/lcw_stage2_direction100_20261204/raw/chla.pkl","/root/autodl-tmp/lcw_stage2_amplitude50_20261204/raw/expr_data_lab.rds","/root/autodl-tmp/lcw_stage2_amplitude50_20261204/raw/dr_A673.rds","/root/autodl-tmp/lcw_nativebranch_20261204.ep0kPF/cells.npz","/root/autodl-tmp/lcw_cvaction10_20261203.v3IwNK/data.npz"):
        with open(loc,"rb") as file:
            h=hashlib.sha256()
            for chunk in iter(lambda:file.read(2**20),b""):h.update(chunk)
        r["sources"][loc]=h.hexdigest()
    a.out.write_text(json.dumps(r,indent=2))
