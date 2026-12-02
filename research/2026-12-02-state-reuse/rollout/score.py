"""Once settings are frozen, fit both panels and score closed and reset paths."""
from dataclasses import replace
import json
import platform

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from develop import BASE, DAYS, FIELD, HERE, PANELS, RESEARCH, RIDGE, Options, digest, dump, fit
from develop import fingerprints, metrics, split_panel
from run import direct

OLD_WORLD = RESEARCH / "2026-12-01-predictive-state"


def matches(initial, groups):
    order = np.empty(len(initial), dtype=int)
    for block in np.unique(groups):
        index = np.flatnonzero(groups == block)
        costs = cdist(initial[index], initial[index], "sqeuclidean")
        np.fill_diagonal(costs, np.inf)
        row, column = linear_sum_assignment(costs)
        order[index[row]] = index[column]
    assert not np.any(order == np.arange(len(order)))
    np.testing.assert_array_equal(groups, groups[order])
    return order


def forecasts(model, initial, groups):
    order = matches(initial, groups)
    pred, clock = model.path(initial)
    outputs = dict(open=pred, erased_middle=model.path(initial, erase=True)[0],
                   wrong_predicted_middle=model.path(initial, order=order)[0],
                   wrong_start=model.path(initial[order])[0],
                   mean_start=model.path(np.broadcast_to(model.mean[0], initial.shape))[0])
    readback = np.stack([(obs - model.mean.mean(0)) @ model.basis @ model.axis + model.times.mean()
                         for obs in [initial, *pred.transpose(1, 0, 2)]], 1)
    return outputs, dict(order=order, source_clock_offset=clock, prediction_clock_readback=readback)


def compare_archive(name, rows, genes, groups, initial, actual):
    def equal(z, mapping):
        for key, value in mapping.items():
            np.testing.assert_array_equal(z[key], value)
    result, files = {}, {}
    p = lambda key: f"{name}_{key}"
    for folder, arms in [("anchored", ("fusion_joint", "fusion_independent")),
                         ("sequential", ("joint", "independent")),
                         ("results", ("direct_ridge", "direct_krr", "stage_mean", "mean_displacement",
                                      "persistence", "rna_ridge", "pca_complement", "I9"))]:
        file = FIELD / folder / "predictions.npz"
        files[str(file.relative_to(RESEARCH)).replace("\\", "/")] = digest(file)
        with np.load(file) as z:
            checks = {"actual": actual, "genes": genes, "initial": initial, "test_rows": rows,
                      "group" if folder == "results" else "groups": groups}
            equal(z, {p(k): v for k, v in checks.items()})
            result.update({f"{folder}_{arm}": z[p(arm)] for arm in arms})
    file = FIELD / "time_probe/predictions.npz"
    files[str(file.relative_to(RESEARCH)).replace("\\", "/")] = digest(file)
    with np.load(file) as z:
        equal(z, {p("held_state"): np.concatenate((initial[:, None], actual), 1),
                  p("genes"): genes, p("group"): groups, p("test_rows"): rows})
        result["time_probe_direct_full"] = np.stack([z[p(f"0_{i}_known_stage_rna")]
                                                    for i in range(1, len(DAYS[name]))], 1)
    return result, files


def score_panel(name, opt):
    hist, units, genes, labels, train, dev, test = split_panel(PANELS[name], name)
    h, groups = hist[train | dev], labels[train | dev]
    obs, blocks = hist[test, 0], units[test]
    args = DAYS[name], RIDGE[name]
    model = fit(h, *args, opt, groups)
    predictions, arrays = forecasts(model, obs, blocks)
    for new, patch in [("plus_clock", dict(clock=True)), ("without_memory", dict(memory=False))]:
        predictions[new] = fit(h, *args, replace(opt, **patch), groups).path(obs)[0]
    before = fit(h, *args, Options(), groups).path(obs)[0]
    # Held future values are first used below, after freezing all source-only forecasts.
    actual = hist[test, 1:]
    for replacement in [np.roll(actual, 1, axis=0), np.full_like(actual, 1e9)]:
        modified = np.concatenate((obs[:, None], replacement), axis=1)
        np.testing.assert_array_equal(model.path(modified[:, 0])[0], predictions["open"])
    middle = actual[:, -2]
    predictions["real_middle"] = model.path(obs, reset=middle)[0]
    predictions["wrong_real_middle"] = model.path(obs, reset=middle, order=arrays["order"])[0]
    previous, files = compare_archive(name, np.flatnonzero(test), genes, blocks, obs, actual)
    np.testing.assert_allclose(previous["results_rna_ridge"], before, atol=1e-10, rtol=0)
    predictions.update(previous)
    return ({k: metrics(v, actual, blocks) for k, v in predictions.items()},
            {**arrays, **predictions, "actual": actual, "initial": obs, "genes": genes, "groups": blocks,
             "rows": np.flatnonzero(test), "training_rows": np.flatnonzero(train | dev)}, files)


def neural_scores(prediction, actual, groups):
    return {str(g): float(np.mean((prediction[groups == g] - actual[groups == g])**2)**.5)
            for g in np.unique(groups)}


def bridge(opt):
    panel = OLD_WORLD / "panel.npz"
    files = {str(panel.relative_to(RESEARCH)).replace("\\", "/"): digest(panel)}
    with np.load(panel) as z:
        train, test = z["labels"] == "train", z["labels"] == "test"
        draws, means, groups = z["draws"], z["means"], z["unit"][test]
        h = means[train].copy()
        h[:, :2] = draws[train, :2].mean(axis=2)
        model = fit(h, np.array([0., 1., 2.]), RIDGE["Cuomo"], opt, z["experiment"][train])
        obs = draws[test, 0].mean(1)
        predictions, arrays = forecasts(model, obs, groups)
        paths = {k: v[:, -1] for k, v in predictions.items()}
        paths["direct_ridge"] = direct(h, obs, 1., False)[:, -1]
        paths["stage_mean"] = np.broadcast_to(h[:, -1].mean(0), obs.shape)
        middle = draws[test, 1].mean(1)
        paths["real_middle"] = model.path(obs, reset=middle)[0][:, -1]
        actual = means[test, -1]
        for seed in (7, 17, 29):
            archive = OLD_WORLD / f"predictions-{seed}.npz"
            files[str(archive.relative_to(RESEARCH)).replace("\\", "/")] = digest(archive)
            with np.load(archive) as prior:
                np.testing.assert_array_equal(prior["test_panel_rows"], np.flatnonzero(test))
                for arm in ("probe_16_open", "direct_16_direct", "no_source_16_open"):
                    paths[f"{arm}_{seed}"] = prior[arm].astype(float).mean(1)
        scores = {k: neural_scores(v, actual, groups) for k, v in paths.items()}
        arrays.update(actual=actual, initial=obs, groups=groups, rows=np.flatnonzero(test),
                      training_rows=np.flatnonzero(train), **paths)
        return scores, arrays, files


def main():
    dev = json.loads((HERE / "development.json").read_text(encoding="utf8"))
    assert dev["fingerprints"] == fingerprints()
    opt = Options(**dev["options"])
    results, arrays, files = {}, {}, {}
    for name in PANELS:
        results[name], a, f = score_panel(name, opt)
        arrays.update({f"{name}_{k}": v for k, v in a.items()})
        files.update(f)
    neural, a, f = bridge(opt)
    arrays.update({f"Bridge_{k}": v for k, v in a.items()})
    files.update(f)
    prediction_path = HERE / "predictions.npz"
    np.savez_compressed(prediction_path, **arrays)
    out = dict(selected=dev["selected"], groups=results, bridge=neural, prior_files=files,
               code_sha256=digest(HERE / "score.py"), freeze_sha256=digest(HERE / "development.json"),
               holdout_plan_sha256=digest(HERE / "HOLDOUT.md"), archive_sha256=digest(prediction_path),
               device="local CPU", processor=platform.processor(), python=platform.python_version(),
               numpy=np.__version__, torch=torch.__version__, future_replacement_exact=True)
    dump(HERE / "scores.json", out)
    print(json.dumps({n: {k: [round(x, 5) for x in r["by_step"]] for k, r in v.items()}
                      for n, v in results.items()}))
    print({k: round(float(np.mean(list(v.values()))), 5) for k, v in neural.items()})


if __name__ == "__main__":
    main()
