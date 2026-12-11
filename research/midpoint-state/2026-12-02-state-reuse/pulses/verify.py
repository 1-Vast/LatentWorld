"""Recompute archived holdout scores against the source panel, without a fitted model."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def verify():
    worst, entries, change_stats = 0.0, 0, {}
    for extra in (False, True):
        record = "schedule-scores.json" if extra else "scores.json"
        archive = "schedule-predictions.npz" if extra else "predictions.npz"
        scores = json.loads((HERE/record).read_text())
        with np.load(HERE/archive, allow_pickle=False) as ar:
            for side in (("original","complement") if extra else ("original",)):
                select = ar["sequence"] == int(side == "complement") if extra else np.ones(len(ar["info"]),bool)
                rep, slot, a, b, track = ar["info"][select].astype(int).T
                # Slot numbers in the supplemental archive and export minutes in the main archive.
                t = 29+slot*10 if extra else slot
                targets, x0 = [], []
                prefix = "complement-" if side == "complement" else ""
                with np.load(HERE/(prefix+"panel.npz"),allow_pickle=False) as source:
                    p = dict(source)
                for r,ti,ai,bi,k in zip(rep,t,a,b,track):
                    key = f"r{r}_"
                    pos = int(np.searchsorted(p[key+"time"],ti))
                    assert p[key+"time"][pos] == ti and p[key+"light"][pos] == ai
                    assert p[key+"light"][pos+10] == bi
                    y = p[key+"y"][k]
                    targets.append([y[pos+19],y[pos+15]])
                    x0.append(y[pos-1])
                targets = np.array(targets,dtype=float)
                np.testing.assert_array_equal(targets,ar["truth"][select])
                x0 = np.array(x0)[:,None]
                block = scores[side] if extra else scores["scores"]
                for method, table in block.items():
                    prediction = ar[method][select]
                    by_rep = []
                    for r, group in table["by_repeat_pair"].items():
                        arms = []
                        for pair, saved in group.items():
                            mask = (rep==int(r)) & (a==int(pair[0])) & (b==int(pair[1]))
                            val = np.sqrt(np.mean((targets[mask]-prediction[mask])**2,axis=0))
                            worst = max(worst,abs(val-saved).max())
                            entries += len(val)
                            arms.append(val)
                        by_rep.append(np.mean(arms))
                    assert abs(np.mean(by_rep)-table["macro"]) < 1e-12
                    if extra and method in ("open","direct_ridge","direct_mlp","swap_changes","reset"):
                        # Within a FOV and time slot, all cells receive the same future schedule.
                        # Event-wise correlation examines heterogeneity of departures from the start.
                        corr = defaultdict(list)
                        for rr,ss in np.unique(np.column_stack([rep,slot]),axis=0):
                            mask = (rep==rr) & (slot==ss)
                            true_delta = (targets-x0)[mask]
                            pred_delta = (prediction-x0)[mask]
                            for h in (0,1):
                                corr[str(rr)].append(float(np.corrcoef(true_delta[:,h],pred_delta[:,h])[0,1]))
                        change_stats[side+"/"+method] = {r:float(np.median(vals)) for r,vals in corr.items()}
    assert worst < 1e-12
    return dict(group_horizon_scores=entries,max_abs_score_error=float(worst),
                median_within_slot_response_change_pearson=change_stats)


if __name__ == "__main__":
    result = verify()
    (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))
