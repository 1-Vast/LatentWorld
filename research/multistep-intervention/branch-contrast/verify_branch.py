"""Independently score archived branch forecasts without loading the fitted models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


METRICS = ("rmse", "cosine", "pearson", "truth_rms", "pred_rms")


def measures(truth, prediction):
    truth_norm = np.linalg.norm(truth, axis=1)
    prediction_norm = np.linalg.norm(prediction, axis=1)
    cosine = np.einsum("ij,ij->i", truth, prediction) / np.maximum(truth_norm * prediction_norm, 1e-12)
    truth_centered = truth - truth.mean(axis=1, keepdims=True)
    prediction_centered = prediction - prediction.mean(axis=1, keepdims=True)
    centered_norm_product = np.linalg.norm(truth_centered, axis=1) * np.linalg.norm(prediction_centered, axis=1)
    pearson = np.einsum("ij,ij->i", truth_centered, prediction_centered) / np.maximum(centered_norm_product, 1e-12)
    dimension_scale = np.sqrt(truth.shape[1])
    return np.column_stack((np.linalg.norm(prediction - truth, axis=1) / dimension_scale,
                            cosine, pearson, truth_norm / dimension_scale, prediction_norm / dimension_scale))


def check_scores(values, reported, label):
    np.testing.assert_allclose(values, [reported[metric] for metric in METRICS],
                               rtol=1e-6, atol=1e-8, err_msg=label)


def check_historical_support(archive, split, gains):
    contexts, replicate = archive[f"{split}_context"], archive[f"{split}_rep"]
    order = np.argsort(contexts, kind="stable").reshape(-1, 2)
    assert (contexts[order[:, 0]] == contexts[order[:, 1]]).all()
    assert (replicate[order[:, 0]] != replicate[order[:, 1]]).all()
    assert len(np.unique(contexts)) == len(order)
    peers = np.empty(len(contexts), dtype=int)
    peers[order.ravel()] = order[:, ::-1].ravel()
    truth = archive[f"{split}_truth"]
    selected = archive[f"{split}_p_selected"]
    np.testing.assert_array_equal(archive[f"{split}_support_p_selected"], selected)
    np.testing.assert_array_equal(archive[f"{split}_support_p_other_number"], truth[peers])
    calibrated = selected + gains["selected"] * (truth[peers] - selected[peers])
    np.testing.assert_allclose(archive[f"{split}_support_p_calibrated_support"], calibrated, rtol=0, atol=1e-14)
    np.testing.assert_allclose(archive[f"{split}_support_p_shrunk_other_number"], gains["other"] * truth[peers],
                               rtol=0, atol=1e-14)
    mean = archive[f"{split}_p_fit_mean"]
    mean_support = mean + gains["mean"] * (truth[peers] - mean[peers])
    np.testing.assert_allclose(archive[f"{split}_support_p_mean_support"], mean_support, rtol=0, atol=1e-14)
    direct = archive[f"{split}_p_direct_ridge"]
    ridge_support = direct + gains["ridge"] * (truth[peers] - direct[peers])
    np.testing.assert_allclose(archive[f"{split}_support_p_ridge_support"], ridge_support, rtol=0, atol=1e-14)


def check_selection(freeze):
    best = freeze["prior_dev_rmse"]
    selected = []
    for index, row in enumerate(freeze["rounds"], start=1):
        assert index == row["round"] and best == row["prior_dev_rmse"]
        candidate = row["candidate"]["rmse"]
        assert row["accepted"] == (candidate < best - 1e-8)
        if row["accepted"]:
            selected.append(row["name"])
            best = candidate
        assert best == row["retained_dev_rmse"]
    assert selected == freeze["selected"]
    return {"rounds": len(freeze["rounds"]), "accepted": selected,
            "initial_dev_rmse": freeze["prior_dev_rmse"], "retained_dev_rmse": best}


def check_test_comparisons(archive, reported):
    truth, groups = archive["test_truth"].astype(float), archive["test_group"]
    selected = archive["test_p_selected"].astype(float)
    selected_error = np.sqrt(np.mean(np.square(selected - truth), axis=1))
    result = {}
    for method, reference in reported.items():
        rival = archive[f"test_p_{method}"].astype(float)
        rival_error = np.sqrt(np.mean(np.square(rival - truth), axis=1))
        difference = selected_error - rival_error
        per_parent = np.array([difference[groups == group].mean() for group in np.unique(groups)])
        resamples = np.random.default_rng(1701).integers(len(per_parent), size=(2000, len(per_parent)))
        bounds = np.percentile(per_parent[resamples].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose(per_parent.mean(), reference["mean"], atol=1e-14, rtol=0, err_msg=method)
        np.testing.assert_allclose(bounds, reference["limits"], atol=1e-14, rtol=0, err_msg=method)
        assert np.count_nonzero(per_parent < 0) == reference["parents_improved"], method
        result[method] = reference
    return result


def verify(directory):
    report = json.loads((directory / "scores.json").read_text(encoding="utf-8"))
    freeze = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    for filename, expected in (("forecasts.npz", report["forecasts_sha256"]),
                               ("freeze.json", report["freeze_sha256"]),
                               ("parents.json", freeze["parent_split_sha256"]),
                               ("calibration.pkl", freeze["model_sha256"])):
        assert sha256((directory / filename).read_bytes()).hexdigest() == expected, filename
    parents = json.loads((directory / "parents.json").read_text(encoding="utf-8"))
    assert len(set().union(*map(set, parents.values()))) == sum(map(len, parents.values()))
    summary = {key: report[key] for key in ("forecasts_sha256", "freeze_sha256")}
    summary["selection"] = check_selection(freeze)
    summary["support_gains"] = freeze["support_gains"]
    with np.load(directory / "forecasts.npz", allow_pickle=False) as archive:
        for subset in ("test", "test_support", "two_active", "two_active_support", "external", "external_support"):
            base = subset.removesuffix("_support")
            truth = archive[f"{base}_truth"].astype(float)
            groups = archive[f"{base}_group"].astype(str)
            assert truth.ndim == 2 and groups.shape == (len(truth),) and truth.size > 0
            assert np.isfinite(truth).all()
            labels = np.unique(groups)
            prefix = f"{subset}_p_"
            methods = sorted(key.removeprefix(prefix) for key in archive.files if key.startswith(prefix))
            assert methods, f"No archived predictions for {subset}"
            scored_methods = {key for key, value in report[subset].items()
                              if isinstance(value, dict) and set(METRICS) <= value.keys()}
            assert set(methods) == scored_methods, f"Predictions and scores differ for {subset}"
            summary[subset] = {"rows": len(truth), "groups": len(labels), "models": {}}
            for method in methods:
                prediction = archive[prefix + method].astype(float)
                assert prediction.shape == truth.shape and np.isfinite(prediction).all()
                values = measures(truth, prediction)
                by_group = {label: values[groups == label].mean(axis=0) for label in labels}
                aggregate = np.mean(list(by_group.values()), axis=0)
                reference = report[subset][method]
                check_scores(aggregate, reference, f"{subset}/{method}")
                degenerate = np.count_nonzero((values[:, -1] < 1e-12) | (values[:, -2] < 1e-12))
                assert degenerate == reference["degenerate_cosine_rows"], f"{subset}/{method} degeneration"
                if "by_id" in reference:
                    assert set(by_group) == set(reference["by_id"])
                    for label, result in by_group.items():
                        check_scores(result, reference["by_id"][label], f"{subset}/{method}/{label}")
                summary[subset]["models"][method] = dict(zip(METRICS, aggregate.tolist(), strict=True))

            if "zero" in methods:
                np.testing.assert_array_equal(archive[prefix + "zero"], np.zeros_like(truth))
            if "negated_selected" in methods:
                np.testing.assert_array_equal(archive[prefix + "negated_selected"], -archive[prefix + "selected"])
            if subset == base:
                assert report[f"{base}_counts"]["rows"] == len(truth)
                assert report[f"{base}_counts"]["groups"] == len(labels)
                assert report[f"{base}_counts"]["contexts"] == len(np.unique(archive[f"{base}_context"]))
                check_historical_support(archive, base, freeze["support_gains"])
        assert set(archive["test_group"].astype(str)) == set(parents["test"])
        pair_parents = set()
        for pair in np.unique(archive["two_active_group"].astype(str)):
            units = set(pair.split("/"))
            assert len(units) == 2 and units <= set(parents["test"]), pair
            pair_parents.update(units)
        assert len(pair_parents) == report["two_active_counts"]["parents"]
        summary["test_selected_minus_comparator"] = check_test_comparisons(archive, report["test_selected_minus_comparator"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.directory), indent=2, allow_nan=False))
