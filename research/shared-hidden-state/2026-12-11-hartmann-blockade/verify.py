"""Replay each archived state and audit equal-calendar action contrasts."""

from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm


def verify(directory):
    scores = json.loads((directory/"scores.json").read_text(encoding="utf-8"))
    tests = 0
    maximum = 0.
    library_sensitivity = {}

    def check(first, second):
        nonlocal tests, maximum
        delta = float(np.max(np.abs(np.asarray(first)-np.asarray(second))))
        assert delta < 1e-11, delta
        maximum = max(maximum,delta)
        tests += 1

    def rms(x):
        return float(np.sqrt(np.mean(x*x)))

    for tag, panel in scores.items():
        with np.load(directory/f"{tag}.npz") as f:
            truth = f["truth"]
            truth_on = f["truth_on"]
            contrast = truth-truth_on
            v, u = f["v"], f["u"]
            restore = np.outer(v,u)
            check(restore@restore,0.)
            shear = -float(f["rate"])*np.eye(len(v)) + f["beta"]*restore
            one = expm(shear/2.)
            # Half-hour composition verifies the physical-time readout independently.
            for name,state in (("cross",f["cached"]),("source_cut",f["source_cut"])):
                readout = f["i_ref"]+np.linalg.matrix_power(one,int(2*f["evaluated_age"]))@state@f["basis"]
                check(readout,f[f"block_{name}"])
            for name,m in panel["scores"].items():
                check(rms(f[f"block_{name}"]-f[f"on_{name}"]-contrast),m["branch"])
            if panel["update"]:
                check(f["i_ref"]+(one@one@one@one@f["updated_state"])@f["basis"],f["updated_cross_update"])
                for kind in ("group","repeat"):
                    retained = f[f"retained_{kind}_basis"]
                    if len(retained):
                        check(retained@f["basis"].T,0.)
                    check(f["updated_cross_update"]+f[f"retained_{kind}_coordinates"]@retained,
                          f[f"updated_retained_{kind}_axes"])
                wide = np.vstack((f["basis"],f["retained_group_basis"]))
                check(f["i_ref"]+np.exp(-2*f["wide_rate"])*f["wide_state"]@wide,
                      f["updated_wide_scalar_update"])
                for name,m in panel["update"].items():
                    check(rms(f[f"updated_{name}"]-f["ref"]-contrast),m["branch"])
                    check(rms(f[f"updated_{name}"]-truth),m["change"])
            if "_pre3" not in tag and tag.endswith("broad2048"):
                a, b = f["actual_block_samples"],f["actual_on_samples"]
                p = f["block_cross"]-f["on_cross"]
                clock = f["block_residual_clock"]-f["on_residual_clock"]
                differences = []
                for i,j in product(range(len(a)),range(len(b))):
                    measurement = np.delete(a,i,axis=0).mean(0)-np.delete(b,j,axis=0).mean(0)
                    differences.append(rms(p-measurement)-rms(clock-measurement))
                library_sensitivity[tag] = [min(differences), max(differences)]

    separation = {}
    examples = {}
    for time in (6,8):
        with (np.load(directory/f"source5_held{time}_broad2048.npz") as a,
              np.load(directory/f"source1.5_held{time}_broad2048.npz") as b):
            common, i, j = np.intersect1d(a["genes"],b["genes"],return_indices=True)
            check(a["truth_on"][i],b["truth_on"][j])
            truth = b["truth"][j]-a["truth"][i]
            scores_history = {}
            pairs = {}
            for k in ("zero","absolute_clock","block_age_clock","residual_clock","source_cut","scalar","axis","cross","cfm"):
                diff = b[f"block_{k}"][j]-a[f"block_{k}"][i]
                scores_history[k] = rms(diff-truth)
                pairs[k] = diff
            examples[time] = dict(genes=common,early_truth=a["truth"][i],late_truth=b["truth"][j],
                                  on=a["truth_on"][i],truth=truth,history=pairs)
            separation[str(time)] = dict(genes=len(common),scores=scores_history)
    _,first,second = np.intersect1d(examples[6]["genes"],examples[8]["genes"],return_indices=True)
    delta = examples[8]["truth"][second]-examples[6]["truth"][first]
    separation["matched_change"] = dict(genes=len(delta), scores={
        k: rms(examples[8]["history"][k][second]-examples[6]["history"][k][first]-delta)
        for k in examples[6]["history"]})
    # A nonpredictive constructive witness: all four observed ages are distinct, so
    # age alone can index a vector that reproduces the measured mean at every node.
    age_effect = {}
    for time,pos in ((6,first),(8,second)):
        row = examples[time]
        for onset,name in ((1.5,"early_truth"),(5.,"late_truth")):
            age = time-onset
            assert age not in age_effect
            age_effect[age] = row[name][pos]-row["on"][pos]
            check(row["on"][pos]+age_effect[age],row[name][pos])
    return dict(checks=tests,max_difference=maximum,history=separation,
                library_leave_one_out_delta=library_sensitivity,clock_witness_ages=sorted(age_effect))


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
