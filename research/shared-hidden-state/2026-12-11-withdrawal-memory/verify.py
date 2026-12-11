"""Verify saved-state path composition and frozen model scoring."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm


def verify(root):
    checks = 0
    maximum = 0.

    def compare(a,b):
        nonlocal checks, maximum
        d = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        assert d < 1e-10, d
        maximum = max(maximum, d)
        checks += 1

    with (root/"primary/scores.json").open() as stream:
        scores = json.load(stream)
    for label, report in scores.items():
        with np.load(root/"primary"/f"{label}.npz") as f:
            basis, baseline = f["basis"], f["base"]
            actual = f["truth"]
            delays = f["times"]
            reality = actual[1]-actual[0]
            true_gap = f["real_on"]-actual[0, :3]
            for k, stats in report.items():
                off, on = f[k+"_predicted_off"], f[k+"_predicted_on"]
                contrast = off[1]-off[0]-reality
                branch = (on-off[0, :3])-true_gap
                compare(np.linalg.norm(contrast, axis=1)/np.sqrt(contrast.shape[-1]), stats["history_rmse"])
                compare(np.linalg.norm(branch, axis=1)/np.sqrt(branch.shape[-1]), stats["branch_rmse"])
                if k.startswith("direct_"):
                    continue
                method = k.rsplit("_", 1)[0].removesuffix("_swap") if k.endswith("_swap_memory") else k.rsplit("_", 1)[0]
                state = f[k+"_states"]
                step = expm(f[f"{method}_off"])
                vector = np.stack([(state@np.linalg.matrix_power(step,int(t)).T)[:, :-2] for t in delays], axis=1)
                compare(baseline+vector@basis, off)
                step = expm(f[f"{method}_on"])
                vector = np.stack([(np.linalg.matrix_power(step,int(t))@state[0])[:-2] for t in delays[:3]])
                compare(baseline+vector@basis, on)

    scores = json.loads((root/"external/results.json").read_text())
    values = json.loads((root/"external/forecasts.json").read_text())["models"]
    for scale, v in values.items():
        for name, forecast in v["forecasts"].items():
            diff = np.asarray(forecast)-np.asarray(v["truth"])
            compare(np.sqrt(np.mean(diff**2, axis=-1)), scores["overlap"][scale]["transfer"][name]["rmse"])
        for repeat, fit in v["update"].items():
            u, v_axis = map(np.asarray, (fit["start_axis"], fit["target_axis"]))
            truth = np.asarray(fit["truth"])
            rho = fit["retained"]
            coefficient = fit["coefficient"]
            u, v_axis = u[:, None], v_axis[:, None]
            nilpotent = v_axis@u.T
            compare(nilpotent@nilpotent, 0.)
            six = rho*(np.eye(len(u))+6*coefficient*nilpotent)
            compare(six@six@truth[0], fit["predictions"]["coupled_open"])
            compare(six@truth[1], fit["predictions"]["coupled_measured"])
            for name, y in fit["predictions"].items():
                compare(np.sqrt(np.mean((y-truth[2])**2)), scores["full_panel"][scale]["update"][repeat][name])
    return dict(checks=checks, max_difference=maximum)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
