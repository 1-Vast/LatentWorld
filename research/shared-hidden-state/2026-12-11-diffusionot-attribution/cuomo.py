"""Check covariance transfer across held Cuomo experiments and measurement halves."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from jerber import advance, change_only, empirical, features, fit, moments, quantiles, ridge, score


EXPECTED = "aae4cd351f90762a2692075c0a390230ba4a82aa89c276ae48f006bb9b80ca2c"


def group_center(values, experiments):
    centered = np.empty_like(values)
    for group in np.unique(experiments):
        part = experiments == group
        centered[part] = values[part] - values[part].mean(0)
    return centered


def identify(cells, experiments):
    rng = np.random.default_rng(20261211)
    rows = []
    for _ in range(40):
        order = np.argsort(rng.random(cells.shape[:-1]), axis=-1)
        permuted = np.take_along_axis(cells, order[..., None], axis=2)
        a, b = [group_center(part.var(axis=2, ddof=1), experiments)
                for part in (permuted[:, :, :8], permuted[:, :, 8:])]
        power = np.mean(a[:, :-1] * b[:, :-1], axis=0)
        reliability = power / np.sqrt(np.mean(a[:, :-1]**2, axis=0) * np.mean(b[:, :-1]**2, axis=0))
        cross = np.mean(a[:, :-1] * b[:, 1:] + b[:, :-1] * a[:, 1:], axis=0) / 2
        rows.append((reliability, np.divide(cross, power, out=np.full_like(cross, np.nan), where=power > 0)))
    report = []
    for step, axis in np.ndindex(2, 3):
        reliabilities = np.array([a[step, axis] for a, _ in rows])
        estimates = np.array([b[step, axis] for _, b in rows])
        finite = estimates[np.isfinite(estimates)]
        report.append({"transition": [step, step+1], "axis": axis+1,
                       "positive_covariance_in_40_partitions": int(len(finite)),
                       "reliability_p10_median_p90": np.quantile(reliabilities, [.1, .5, .9]).tolist(),
                       "slope_p10_median_p90": np.quantile(finite, [.1, .5, .9]).tolist() if len(finite) else []})
    return report


def run(path, out):
    if sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Cuomo archive has the wrong identity")
    with np.load(path, allow_pickle=False) as data:
        cells, labels, units, experiments = [data[key] for key in ("draws", "labels", "unit", "experiment")]
    tr, te = labels == "train", labels == "test"
    assert len(cells) == 77 and tr.sum() == 59 and te.sum() == 18 and len(set(units[te])) == 3
    use = cells[tr].reshape(-1, cells.shape[-1]).astype(float)
    center = use.mean(0)
    _, s, v = np.linalg.svd(use - center, full_matrices=False)
    x = (cells - center) @ (v[:3].T / (s[:3]/np.sqrt(len(use))))
    means, cov = moments(x)
    actual_endpoint = empirical(x[te, 2])
    opened = means[te, 0], cov[te, 0]
    train_cov = cov[tr].mean(0)
    design = features((means[:, 0], cov[:, 0]))
    train_quantiles = empirical(x[tr])
    half_curves = [empirical(x[:, 1, h::2]) for h in (0, 1)]
    input_size = train_quantiles.shape[2:]

    def direct(labels):
        return ridge(design[tr], labels.reshape(tr.sum(), -1), design[te], 10).reshape(te.sum(), *input_size)

    point = {name: fit(means[tr], cov[tr], np.ones((tr.sum(), 2)), diffuse)
             for name, diffuse in (("deterministic", False), ("diffusive", True))}
    models, arrays = {}, {}
    for name, params in point.items():
        middle = advance(opened, 1., *params)
        end = advance(middle, 1., *params)
        models[name] = quantiles(middle), quantiles(end)
    models["same_mean_training_covariance"] = (quantiles((middle[0], np.broadcast_to(train_cov[1], middle[1].shape))),
                                               quantiles((end[0], np.broadcast_to(train_cov[2], end[1].shape))))
    models["template"] = train_quantiles[:, 1].mean(0), train_quantiles[:, 2].mean(0)
    models["direct"] = direct(train_quantiles[:, 1]), direct(train_quantiles[:, 2])
    for name, (cut, forecast) in models.items():
        arrays[name] = [score(forecast, cut, actual_endpoint, half[te], units[te]) for half in half_curves]
    arrays["direct_change"] = [change_only(direct(train_quantiles[:, 2] - half[tr]), actual_endpoint, half[te], units[te])
                               for half in half_curves]
    summary = {n: {metric: float(np.sqrt(np.mean([h[metric]**2 for h in fs])))
                   for metric in fs[0] if metric.endswith("_rmse")} for n, fs in arrays.items()}
    parameters = {k: [a.tolist(), b.tolist(), float(d)] for k, (a, b, d) in point.items()}
    result = {"sha256": EXPECTED, "held_experiments": np.unique(units[te]).tolist(), "aggregate": summary,
              "half_fold_scores": arrays, "cross_population_variance": identify(x[tr], experiments[tr])}
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "forecasts.json").write_text(json.dumps({"models": {name: [a.tolist() for a in vals]
         for name, vals in models.items()}, "parameters": parameters}, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
