"""Post-hoc random orthogonal axes and full shared-gene controls."""
import json
from pathlib import Path

import numpy as np

from run import fit

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "2026-12-01-predictive-state"
features = json.loads((OLD / "panel.json").read_text())["features"]
genes = [feature.split("_")[0] for feature in features]
indices = list(range(len(genes)))
if not (HERE / "lung-inputs.npz").exists():
    import hashlib
    import h5py
    from scipy.sparse import csr_matrix
    def values(node):
        if isinstance(node, h5py.Group):
            return node["categories"][:].astype(str)[node["codes"][:]]
        return node[:]
    path = HERE / "lung-source.h5ad"
    with h5py.File(path) as h:
        raw = h["raw/X"]
        matrix = csr_matrix((raw["data"][:], raw["indices"][:], raw["indptr"][:]), shape=tuple(raw.attrs["shape"]))
        assert np.allclose(matrix.data, np.round(matrix.data)) and (matrix.data >= 0).all()
        depth = np.asarray(matrix.sum(1)).ravel()
        valid = values(h["obs/is_primary_data"]).astype(bool) & (depth > 0) & (values(h["obs/tissue"]).astype(str) == "lung")
        features_raw = values(h["raw/var/_index"]).astype(str).tolist()
        counts = matrix[valid][:, [features_raw.index(gene) for gene in genes]].toarray()
        expression = np.log1p(counts / depth[valid, None] * 1e4)
        assert len(expression) >= 1888
        np.savez_compressed(HERE / "lung-inputs.npz", expression=expression, genes=genes)
        receipt = dict(version="2025-11-08", source_id="6e00ccf7-0749-46ef-a999-dba785630d52", discover_id="abc9f4b8-a573-4aab-990a-fe943c7d83d7", sha256=hashlib.sha256(path.read_bytes()).hexdigest(), primary_positive_depth_lung_cells=int(valid.sum()), raw_shape=list(matrix.shape), title=h["uns/title"][()].decode(), citation=h["uns/citation"][()].decode(), donors=np.unique(values(h["obs/donor_id"])).tolist(), assay=np.unique(values(h["obs/assay"])).tolist())
        (HERE / "lung-source-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
cache = np.load(HERE / "lung-inputs.npz")
data = np.load(OLD / "panel.npz")
train = np.flatnonzero(data["labels"] == "train")
test = np.flatnonzero(data["labels"] == "test")
x = data["draws"].mean(2).astype(float)[:, :, indices]
y = data["means"][:, :, indices]
static = data["draws"][train, :2][:, :, :, indices].reshape(-1, len(genes)).astype(float)
center = static.mean(0)
primary = cache["expression"]
sample = primary[np.random.default_rng(832).permutation(len(primary))[:1888]]
cuomo_sample = static[np.random.default_rng(832).permutation(len(static))[:1888]]
bases = {"primary_lung": np.linalg.svd(sample - sample.mean(0), full_matrices=False)[2][:8].T,
         "cuomo1888": np.linalg.svd(cuomo_sample - cuomo_sample.mean(0), full_matrices=False)[2][:8].T,
         "full16": np.eye(len(genes))}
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
    summary[path] = dict(primary=scores["primary_lung"], cuomo1888=scores["cuomo1888"], full16=scores["full16"],
                         random_mean=float(random.mean()), random_std=float(random.std()),
                         random_min=float(random.min()), random_max=float(random.max()),
                         random_quantiles=np.quantile(random, [.025, .5, .975]).tolist(),
                         random_at_least_as_good=int((random <= scores["primary_lung"]).sum()))
np.savez_compressed(HERE / "lung-predictions.npz", test_rows=test, **predictions)
(HERE / "lung-results.json").write_text(json.dumps(dict(
    status="post-hoc lung protocol recovery; random axes exploratory", budget=1888, genes=genes, rank=8, seeds=list(range(100)),
    calibration="Cuomo training static center and training day2 complement mean",
    summary=summary, rows=rows), indent=2) + "\n")
print(json.dumps(summary, indent=2))
