"""Recompute qualification by vectorized ranks using an independent workbook reader."""
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


path = next(Path("raw/PMC4388482.1").glob("NIHMS*.xlsx"))
wb = load_workbook(path,read_only=True,data_only=True)
sheet = list(wb["Database 3 - GI50 data"].values)
groups=json.loads(Path("crystal-qualification.json").read_text())
record={}
for first,g in groups.items():
    for row in g["pairwise"]:
        suffix = "LR" if first=="lapatinib" else "GR"
        ids=[sheet[0].index(f"{p} {suffix}{i}") for p in row["parents"] for i in (1,2,3)]
        all_ids=[sheet[0].index(k["derivative"]) for v in g["derivative_minima"].values() for k in v]
        actions = [r for r in sheet[3:] if all(isinstance(r[i],(int,float)) and math.isfinite(r[i]) for i in all_ids)]
        value=np.array([[r[i] for i in ids] for r in actions])
        high=np.array([max(v for v in r[1:] if isinstance(v,(int,float)) and math.isfinite(v)) for r in actions])
        rounded=np.array([[float(format(v,".2g")) for v in r] for r in value])
        interior=((value>high[:,None]/1e4)&(value<high[:,None])&
                  ~np.isclose(value,rounded,rtol=1e-12,atol=0)).all(axis=1)
        a,b=np.triu_indices(len(value),1)
        signs=np.sign(value[a]-value[b])
        found=signs[:,0]*signs[:,3]<0
        compatible=found&(signs[:,:3]==signs[:,0:1]).all(axis=1)&(signs[:,3:]==signs[:,3:4]).all(axis=1)
        strict=interior[a]&interior[b]
        counts=[int(x.sum()) for x in [found,compatible,found&strict,compatible&strict]]
        expect=[row[k] for k in ["discover","confirm_in_both_other_derivatives","interior_discover","interior_confirm"]]
        assert counts==expect and len(value)==g["n_actions"]
        record[" / ".join(row["parents"])]=dict(n_actions=len(value),all_counts=counts)
Path("crystal-verification.json").write_text(json.dumps(record,indent=2)+"\n")
print(record)
