"""Evaluate the endpoint shrinkage comparison using the original well-level estimands."""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import average_by_well, per_well


METHODS = ("fm0", "fm05", "fm1", "teacher", "distill")
DIRECT = ("direct_raw", "direct_history")


def score(path):
    with np.load(path) as archive:
        data = {k:archive[k] for k in archive.files}
    cut = (int(data["cut"][0])-49)//5
    outcomes = data["truth"][:,cut:]
    fields = [m+s for m in METHODS for s in ("","_swap","_restart","_skip")] + list(DIRECT)
    by_arm = {"continue":{}, "inhibit":{}}
    branch, units = {}, {}
    for day in np.unique(data["date"]):
        contrasts = {}
        for arm, dates in by_arm.items():
            mask = (data["date"]==day) & (data["arm"]==arm)
            truth = outcomes[mask]
            wells = np.array([f"{p}/{w}" for p,w in zip(data["plate"][mask], data["well"][mask])])
            indices = [np.flatnonzero(wells==w) for w in np.unique(wells)]
            assert indices
            units[f"{day}/{arm}"] = [len(indices),int(mask.sum())]
            dates[str(day)] = {}
            for key in fields:
                v = data[key][mask,cut:]
                assert np.isfinite(v).all()
                rows = []
                for i in indices:
                    # Within-well spread is a nonlinear future query; it cannot be
                    # recovered by matching the two arm means.
                    dispersion = abs(np.std(v[i],axis=0)-np.std(truth[i],axis=0)).mean()
                    rows.append([*per_well(v[i],truth[i]),dispersion])
                dates[str(day)][key] = np.mean(rows,axis=0).tolist()
            contrasts[arm] = {"truth":average_by_well(truth,wells)}
            for m in METHODS + DIRECT:
                z = data[m+"_if_inhibit"][mask,cut:] - data[m+"_if_continue"][mask,cut:]
                contrasts[arm][m] = average_by_well(z,wells)
        truth_delta = contrasts["inhibit"]["truth"] - contrasts["continue"]["truth"]
        branch[str(day)] = {}
        for m in METHODS + DIRECT:
            est = (contrasts["inhibit"][m] + contrasts["continue"][m])/2
            branch[str(day)][m] = float(np.sqrt(np.mean((est-truth_delta)**2)))
    return dict(units=units,by_date=by_arm,macro={a:{m:np.mean([v[m] for v in z.values()],axis=0).tolist()
                          for m in fields} for a,z in by_arm.items()},branch_by_date=branch,
                branch_macro={m:float(np.mean([s[m] for s in branch.values()])) for m in METHODS+DIRECT})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    files = sorted(out.glob("*/predictions.npz"))
    assert len(files)==7
    result = {"order":["cell_mse","within_well_W1","final_block_cell_mse","within_well_sd_absolute_error"],
              "panels":{f.parent.name:score(f) for f in files}}
    (out/"shrink_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
