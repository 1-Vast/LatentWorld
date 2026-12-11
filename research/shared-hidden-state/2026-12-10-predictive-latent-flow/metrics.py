"""Score cell identity, distributions and factual arm contrasts at physical times."""
import argparse
import json
from pathlib import Path

import numpy as np


MODELS = ("pca_step", "pca_fm", "rrr_step", "rrr_fm")
DIRECT = ("direct_raw", "direct_history", "direct_pca", "direct_rrr")


def per_well(pred, truth):
    squared = (pred-truth)**2
    # Equal numbers of observed and predicted cells within the same physical well.
    distance = abs(np.sort(pred, axis=0)-np.sort(truth, axis=0))
    return [squared.mean(), distance.mean(), squared[:, -1].mean()]


def average_by_well(values, wells):
    return np.mean([values[wells == w].mean(axis=0) for w in np.unique(wells)], axis=0)


def score(path):
    with np.load(path, allow_pickle=False) as p:
        truth = p["truth"]
        assert truth.shape[1] == 28
        cuts = np.unique(p["cut"])
        assert len(cuts) == 1
        cut = (int(cuts[0])-49)//5
        counts, scores, contrasts = {}, {}, {}
        methods = list(MODELS + DIRECT)
        methods.extend(m+"_"+tag for m in MODELS for tag in ("swap", "skip", "restart"))
        methods.extend(m+"_"+tag for m in ("rrr_fm","pca_fm") for tag in ("rk2","rk8"))
        for day in np.unique(p["date"]):
            today = p["date"] == day
            counts[str(day)] = {}
            arm_means = {}
            for arm in np.unique(p["arm"][today]):
                mask = today & (p["arm"] == arm)
                wells = np.array([f"{b}/{w}" for b,w in zip(p["plate"][mask], p["well"][mask])])
                groups = [np.flatnonzero(wells == w) for w in np.unique(wells)]
                y = truth[mask, cut:]
                counts[str(day)][str(arm)] = [len(groups),len(y)]
                factual = {}
                for m in methods:
                    a = p[m][mask,cut:]
                    assert a.shape == y.shape and np.isfinite(a).all(), (path,m,day,arm)
                    factual[m] = np.mean([per_well(a[i],y[i]) for i in groups],axis=0).tolist()
                scores.setdefault(str(arm),{})[str(day)] = factual
                if str(arm) in ("continue","inhibit"):
                    arm_means[str(arm)] = {"truth":average_by_well(y,wells)}
                    for m in MODELS + DIRECT:
                        a = p[m+"_if_inhibit"][mask,cut:] - p[m+"_if_continue"][mask,cut:]
                        arm_means[str(arm)][m] = average_by_well(a,wells)
            if set(arm_means) == {"continue","inhibit"}:
                measured = arm_means["inhibit"]["truth"] - arm_means["continue"]["truth"]
                contrast = {"measured":measured.tolist()}
                for m in MODELS + DIRECT:
                    delta = (arm_means["continue"][m] + arm_means["inhibit"][m])/2
                    contrast[m] = float(np.sqrt(np.mean((measured-delta)**2)))
                contrasts[str(day)] = contrast
        macro = {a:{m:np.mean([v[m] for v in days.values()],axis=0).tolist() for m in methods}
                 for a,days in scores.items()}
        interaction = {}
        for arm, days in scores.items():
            rows = []
            for day, s in days.items():
                pca_gain = np.array(s["pca_step"])-s["pca_fm"]
                rrr_gain = np.array(s["rrr_step"])-s["rrr_fm"]
                rows.append((rrr_gain-pca_gain).tolist())
            interaction[arm] = np.mean(rows,axis=0).tolist()
        return dict(cut=int(cuts[0]), steps_scored=28-cut, counts=counts, by_date=scores,
                    macro=macro, branch_by_date=contrasts, interaction=interaction,
                    branch_macro={m:float(np.mean([b[m] for b in contrasts.values()]))
                                  for m in MODELS+DIRECT} if contrasts else {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    out = parser.parse_args().out
    files = sorted(out.glob("*/predictions.npz"))
    assert len(files) == 7, [f.parent.name for f in files]
    result = {"order":["cell_mse","within_well_W1","final_block_cell_mse"],
              "panels":{f.parent.name:score(f) for f in files}}
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
