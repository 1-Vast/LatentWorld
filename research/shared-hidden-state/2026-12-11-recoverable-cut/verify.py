"""Recompute archived predictions and mutate every excluded cardiac outcome."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

from residual import fold, rms


def verify(source, directory):
    with np.load(source) as f:
        data, covariance, batch = (f[k] for k in ("samples","covariance","batch"))
        assert len(set(f["donors"])) == len(batch) == 19
    changed = data.copy()
    changed[:,1,2] += 14.
    changed[:,0,2] -= 9.
    report = json.loads((directory/"primary/scores.json").read_text())
    count = 0
    largest = 0.

    def check(x,y):
        nonlocal count,largest
        delta = float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
        assert delta < 1e-10,delta
        largest = max(largest,delta)
        count += 1

    for held in sorted(set(batch)):
        for half in (0,1):
            tag = f"batch{held}_half{half}"
            _, mutated = fold(changed,covariance,batch,held,half)
            with np.load(directory/"primary"/f"{tag}.npz") as f:
                for k in f.files:
                    if k != "actual":
                        check(f[k],mutated[k])
                assert not np.array_equal(f["actual"],mutated["actual"])
                weights = [k[:-len("_generator")] for k in f.files if k.endswith("_generator")]
                for label in weights:
                    q1 = expm(f[label+"_generator"]*2)
                    q2 = q1@q1
                    head = f[label+"_decoder"]
                    check(q2,f[label+"_transition"])
                    check((f[label+"_init"]@q2.T@q2.T)@head,f["pred_"+label+"_open"])
                    for variant in ("open","read_residual","restart","free_prefix","swap_same_donor"):
                        z = f[label+"_state_"+variant]
                        check(z@q2.T@head,f["pred_"+label+"_"+variant])
                for mode,m in report[tag]["observed"].items():
                    difference = f["pred_"+mode]-f["actual"]
                    check(rms(difference),m["endpoint"])
                    check(rms(difference-difference.mean(0)),m["within_batch"])

    transferred = directory/"transfer"
    if transferred.is_dir():
        result = json.loads((transferred/"scores.json").read_text())
        forecasts = json.loads((transferred/"forecast.json").read_text())
        for k,panel in forecasts.items():
            target = np.asarray(panel["truth"])
            for name,v in panel["predictions"].items():
                d = np.asarray(v)-target
                d -= d.mean(1,keepdims=True)
                check(np.sqrt(np.mean(d**2,axis=(1,2))),result["external"][k][name])
    return dict(checks=count,max_difference=largest,mutated_all_excluded_D11_D15=True)


if __name__ == "__main__":
    print(json.dumps(verify(*(Path(x) for x in sys.argv[1:])),indent=2))
