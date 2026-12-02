"""Post-hoc random orthogonal axes and full shared-gene controls."""
import json
from pathlib import Path

import numpy as np

from run import fit

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "2026-12-01-predictive-state"
cache = np.load(HERE / "singlecell-inputs.npz")
genes = cache["genes"].tolist()
features = json.loads((OLD / "panel.json").read_text())["features"]
indices = [[feature.split("_")[0] for feature in features].index(gene) for gene in genes]
data = np.load(OLD / "panel.npz")
train = np.flatnonzero(data["labels"] == "train")
test = np.flatnonzero(data["labels"] == "test")
x = data["draws"].mean(2).astype(float)[:, :, indices]
y = data["means"][:, :, indices]
static = data["draws"][train, :2][:, :, :, indices].reshape(-1, len(genes)).astype(float)
center = static.mean(0)
primary = cache["primary_liver"]
sample = primary[np.random.default_rng(832).permutation(len(primary))[:146]]
bases = {"primary_liver": np.linalg.svd(sample - sample.mean(0), full_matrices=False)[2][:8].T,
         "full14": np.eye(len(genes))}
for seed in range(100):
    bases[f"random_{seed}"] = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(genes), 8)))[0]
rows = []
predictions = {}
for name, basis in bases.items():
    state = (x - center) @ basis
    inputs = np.concatenate([np.column_stack([state[train, t], np.full(len(train), t)]) for t in (0, 1)])
    targets = np.concatenate([state[train, t + 1] for t in (0, 1)])
    model = fit(inputs, targets)
    first = model(np.column_stack([state[test, 0], np.zeros(len(test))]))
    complement = y[train, 2].mean(0) - center
    complement = complement - (complement @ basis) @ basis.T
    for path, origin in (("open", first), ("restart", state[test, 1])):
        prediction = model(np.column_stack([origin, np.ones(len(test))])) @ basis.T + center + complement
        predictions[f"{name}_{path}"] = prediction
        errors = []
        for unit in np.unique(data["unit"][test]):
            use = data["unit"][test] == unit
            error = float(np.sqrt(np.mean((prediction[use] - y[test, 2][use]) ** 2)))
            errors.append(error)
            rows.append(dict(source=name, path=path, unit=str(unit), rmse=error))
summary = {}
for path in ("open", "restart"):
    scores = {name: float(np.mean([row["rmse"] for row in rows if row["source"] == name and row["path"] == path]))
              for name in bases}
    random = np.array([scores[f"random_{seed}"] for seed in range(100)])
    summary[path] = dict(primary=scores["primary_liver"], full14=scores["full14"],
                         random_mean=float(random.mean()), random_std=float(random.std()),
                         random_min=float(random.min()), random_max=float(random.max()),
                         random_quantiles=np.quantile(random, [.025, .5, .975]).tolist(),
                         random_at_least_as_good=int((random <= scores["primary_liver"]).sum()))
np.savez_compressed(HERE / "axis-control-predictions.npz", test_rows=test, **predictions)
(HERE / "axis-control-results.json").write_text(json.dumps(dict(
    status="post-hoc exploratory", genes=genes, rank=8, seeds=list(range(100)),
    calibration="Cuomo training static center and training day2 complement mean",
    summary=summary, rows=rows), indent=2) + "\n")
print(json.dumps(summary, indent=2))
