"""Independent NumPy V-statistic scoring of saved expression populations."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
panel = np.load(HERE / "panel.npz")
checks, files = [], []


def distances(left, right):
    return np.sqrt(np.maximum(((left[:, None, :] - right[None, :, :]) ** 2).sum(-1), 0))


for seed in (7, 17, 29):
    path = HERE / f"predictions-{seed}.npz"
    saved = np.load(path)
    receipt = json.loads((HERE / f"fit-{seed}.json").read_text())
    ids = saved["test_panel_rows"]
    np.testing.assert_array_equal(ids, np.flatnonzero(panel["labels"] == "test"))
    units = panel["unit"][ids]
    for mode, model in receipt["models"].items():
        for budget, paths in model["scores"].items():
            for name, scores in paths.items():
                if name == "path_gap":
                    continue
                prediction = saved[f"{mode}_{budget}_{name}"].astype(np.float64)
                stage = 1 if name == "middle" else 2
                means = panel["means"][ids, stage].astype(np.float64)
                stds = panel["stds"][ids, stage].astype(np.float64)
                observed = panel["draws"][ids, stage].astype(np.float64)
                squared = ((prediction.mean(1) - means) ** 2).mean(1)
                std_squared = ((prediction.std(1, ddof=0) - stds) ** 2).mean(1)
                energy = np.array([
                    (2 * distances(p, y).mean() - distances(p, p).mean() - distances(y, y).mean())
                    / np.sqrt(prediction.shape[-1])
                    for p, y in zip(prediction, observed)
                ])
                for unit, original in scores.items():
                    select = units == unit
                    actual = dict(rmse=float(np.sqrt(squared[select].mean())),
                                  std_rmse=float(np.sqrt(std_squared[select].mean())),
                                  energy=float(energy[select].mean()))
                    checks.append(dict(seed=seed, mode=mode, budget=int(budget), path=name, unit=unit,
                                       actual=actual, original=original,
                                       difference={key:abs(actual[key]-original[key]) for key in actual}))
    files.append(dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      populations=len(saved.files)-1))
maximum = {metric:max(row["difference"][metric] for row in checks)
           for metric in ("rmse", "std_rmse", "energy")}
result = dict(n_unit_path_checks=len(checks), files=files, maximum_difference=maximum,
              tolerance=2e-6, passed=all(value < 2e-6 for value in maximum.values()), checks=checks)
(HERE / "prediction-rescore.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
print(json.dumps({key:value for key,value in result.items() if key != "checks"}, indent=2))
assert result["passed"]
