"""Separate encoder gradient paths and swap only the cut-state increments."""

import argparse
import json
from pathlib import Path

import numpy as np

import joint_encoder as base


def fit(q0, panel, data, kind, path):
    original = base.objective

    def routed(q, log_rate, examples, cov, replay, family):
        parts = original(q, log_rate, examples, cov, replay, family)
        if path == "current":
            parts["q"] -= parts["future_q"]
        if path == "future":
            parts["q"] = parts["future_q"] - 2 * replay * (cov @ q)
        return parts

    try:
        base.objective = routed
        return base.train_model(q0, data, panel.cov, "joint", kind)
    finally:
        base.objective = original


def state_interventions(panel, q, rate, reader, swaps, losses):
    i, j = panel.first, panel.second
    first = np.exp(-panel.hours[i, None] / 24 * np.exp(rate))
    second = np.exp(-panel.hours[j, None] / 24 * np.exp(rate))
    start = panel.xs[i] @ q
    predicted = start * first
    observed = panel.xs[j] @ q
    delta = predicted - start
    innovation = observed - predicted
    own, other, weight = swaps
    n = len(i)
    eligible = np.bincount(own, minlength=n) > 0
    target = panel.yt[j]
    change = target - panel.ys[j]
    np.testing.assert_allclose(np.bincount(own, weights=weight, minlength=n)[eligible], 1)

    saved = {"eligible": eligible, "start": start, "predicted_cut": predicted, "observed_cut": observed}
    for label, correct, wrong in (
        ("prefix", predicted, start[own] + delta[other]),
        ("innovation", predicted + innovation / 2, predicted[own] + innovation[other] / 2),
    ):
        correct_end = (correct * second) @ reader
        wrong_end = (wrong * second[own]) @ reader
        for suffix, good_error, bad_error in (
            ("endpoint", correct_end - target, wrong_end - target[own]),
            ("change", correct_end - correct @ reader - change, wrong_end - wrong @ reader - change[own]),
        ):
            good = np.mean(good_error**2, axis=1)
            bad = np.mean(bad_error**2, axis=1)
            losses[f"{label}_own_{suffix}"] = np.where(eligible, good, np.nan)
            losses[f"{label}_swap_{suffix}"] = np.where(
                eligible, np.bincount(own, weights=weight * bad, minlength=n), np.nan)
        saved.update({f"{label}_own_cut": correct, f"{label}_swap_cut": wrong})
    skipped_end = (start * second) @ reader
    losses["prefix_skip_change"] = np.where(
        eligible, np.mean((skipped_end - start @ reader - change)**2, axis=1), np.nan)
    return saved


def run(args):
    panel = base.load_panel(args.edges, args.geometry)
    data = base.training_examples(panel)
    swaps = base.swap_index(panel)
    saved_weights = np.load(args.prior / "weights.npz")
    original = json.loads((args.prior / "summary.json").read_text(encoding="utf-8"))
    assert base.sha256(args.edges) == original["inputs"]["edges_sha256"]
    assert base.sha256(args.geometry) == original["inputs"]["geometry_sha256"]
    q0 = saved_weights["init_static"]
    i, j = panel.first, panel.second
    selected, other, _ = swaps
    counts = {role: {"windows": int(np.unique(selected[panel.split[i[selected]] == role]).size),
                     "swaps": int(np.count_nonzero(panel.split[i[selected]] == role)),
                     "pools": int(np.unique(panel.pool[i[selected[panel.split[i[selected]] == role]]]).size)}
              for role in ("val", "test")}
    summary = dict(inputs=original["inputs"], matched=counts, scores={}, training={})
    arrays = dict(first=i, second=j, pool=panel.pool[i], donor=panel.donor[i], split=panel.split[i],
                  swap_own=selected, swap_other=other, swap_weight=swaps[2],
                  target=panel.yt[j], measured_cut=panel.ys[j])
    for kind in ("flow", "direct"):
        for path in ("frozen", "both", "current", "future"):
            label = kind + "_" + path
            prior_label = kind + "_" + ("joint" if path == "both" else path)
            if path == "frozen":
                q, rate, reader = [saved_weights[prior_label + "_" + k] for k in ("encoder", "log_rate", "reader")]
                info = original["training"][prior_label]
            else:
                q, rate, reader, info = fit(q0, panel, data, kind, path)

            def evaluate(x, a, b):
                return ((x @ q) * base.attenuation(a, b, rate, kind)[0]) @ reader

            forecast, losses = base.assess(panel, evaluate, swaps)
            if path in ("frozen", "both"):
                before = base.summarize(panel, losses)
                for role in ("val", "test"):
                    keys = ("open", "mid", "updated", "open_change", "updated_change")
                    before_scores = before[role]["all"]
                    prior_scores = original["scores"][prior_label][role]["all"]
                    np.testing.assert_allclose([before_scores[k] for k in keys],
                                               [prior_scores[k] for k in keys], atol=1e-11)
            if kind == "flow":
                forecast.update(state_interventions(panel, q, rate, reader, swaps, losses))
            summary["scores"][label] = base.summarize(panel, losses)
            summary["training"][label] = info
            arrays.update({f"{label}_{k}": v for k, v in forecast.items()})
            arrays.update({f"{label}_mse_{k}": v for k, v in losses.items()})
            arrays.update({label + "_encoder": q, label + "_log_rate": rate, label + "_reader": reader})
    for key in ("stage_mean", "fixed_flow_frozen", "full_direct", "full_pair_direct", "direct_gradual"):
        summary["scores"][key] = original["scores"][key]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "predictions_weights.npz", **arrays)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("edges", "geometry", "prior", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
