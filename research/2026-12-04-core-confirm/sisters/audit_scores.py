"""Recompute both observed-sister and four-descendant evaluations from arrays."""
import json
from pathlib import Path

import numpy as np


def audit():
    errors = []
    for name in ("LARRY","CellTag"):
        with np.load(name+"-conditionals.npz") as ar:
            results=json.loads(Path(name+"-summary.json").read_text())
            for family,reported in results["means"].items():
                total=0.
                for direction in range(2):
                    truth=ar[f"truth-{direction}"]
                    model=ar[f"{direction}-{family}"]
                    # Some observed sister categories are absent in a test clone,
                    # so they should carry zero weight in the expectation.
                    per_clone=np.einsum("ijk,ijk->i",truth,-np.log(np.maximum(model,1e-14)))
                    total+=float(per_clone.mean())/2
                errors.append(abs(total-reported))
    for name in ("CellTag","M-csf","G-csf","Biddy-D9","Biddy-D12"):
        with np.load(name+"-four.npz") as ar:
            truth=ar["truth"]
            assert len(set(ar["IDs"]))==len(truth) and ((truth>=0)&(truth<=1+1e-12)).all()
            results=json.loads(Path(name+"-four.json").read_text())
            for k,stats in results["Brier"].items():
                p=ar[k]
                assert (((p>=-1e-8)&(p<=1+1e-8))).all()
                recomputed=(truth*(1-p)**2+(1-truth)*p**2).mean()
                errors.append(abs(recomputed-stats["mean"]))
    assert max(errors)<1e-11
    Path("audit.json").write_text(json.dumps({"checks":len(errors),"max_abs_difference":max(errors)},indent=2))


if __name__=="__main__":
    audit()
