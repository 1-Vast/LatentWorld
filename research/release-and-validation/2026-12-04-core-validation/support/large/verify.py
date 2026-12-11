"""Check that the saved outputs and cell IDs reproduce the benchmark summary."""
from itertools import combinations
from pathlib import Path
import hashlib
import json

import numpy as np


def main():
    summary=json.loads(Path("results.json").read_text())
    menu=summary["menu"]
    ood=np.flatnonzero(summary["heldout"])
    matches=[(i,j) for i,j in combinations(ood,2)
             if menu[i][0]!=menu[j][0] and menu[i][1]==menu[j][1]]
    errors=[]; tables={}
    with np.load("predictions.npz") as records:
        for group,stats in summary["metrics"].items():
            ids=records[group+"-source"]
            assert len(np.unique(ids))==2048
            assert hashlib.sha256(ids.tobytes()).hexdigest()==summary["source_sha"][group]
            pts=records[group+"-indices"]; w=records[group+"-weight"]
            assert len(np.unique(ids[pts]))==8 and np.all(w>0) and abs(w.sum()-1)<1e-12
            dense=records[group+"-240-dense"].astype(float)
            sparse=records[group+"-240-sparse"].astype(float)
            err=sparse-dense
            arm=np.mean([np.linalg.norm(err[i])/8 for i in ood])
            branch=np.mean([np.linalg.norm(err[i]-err[j])/8 for i,j in matches])
            errors.extend([abs(arm-stats["arm_rmse"]),abs(branch-stats["matched_dose_branch_rmse"])])
            assert len(matches)==stats["observed_matched_pairs"]
            tables[group]={}
            for size in (12,64,240):
                times=[v for v in summary["timing"] if v["group"]==group and v["n"]==size]
                assert len(times)==7
                tables[group][size]={m:1000*float(np.median([v[m] for v in times])) for m in ("dense","sparse")}
    assert max(errors)<1e-7
    out=dict(source_groups=len(tables),numeric_metrics=len(errors),max_difference=float(max(errors)),
             mean_errors_recalculated_from_vectors=True,median_ms=tables)
    Path("verify.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    main()
