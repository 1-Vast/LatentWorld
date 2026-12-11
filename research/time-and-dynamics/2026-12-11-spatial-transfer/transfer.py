"""Score the frozen source update on unseen tumor harvests and physical horizons."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


MODEL_STAGES = {"WM4237-1": (0, 14, 42, 70, 94), "WM4007": (0, 14, 44, 73, 133)}
COMPACT = ("static_2", "target_pca_2", "stage_direction_2", "static_4", "target_pca_4", "full_direct")


def projections(count_file, source_dir):
    with np.load(count_file, allow_pickle=False) as obs:
        counts = obs["counts"]
        expression = np.log1p(10000 * counts.astype(np.float64) / counts.sum(1, keepdims=True))
        names = obs["gene_symbols"].tolist()
        repeat = Counter(names)
        unique = {k: i for i, k in enumerate(names) if repeat[k] == 1 and k}
        data = {(model, stage): (int(day), x) for model, stage, day, x
                in zip(obs["model"], obs["stage"], obs["day"], expression)}
        if len(data) != 12:
            raise ValueError("Expected the 12 distinct stages and mouse harvests")
    # The source split attaining the frozen median has a single encoder/decoder per rank.
    summary = json.loads((source_dir / "late_result" / "scores.json").read_text())
    folds = summary["folds"]
    q = float(np.median([row["observed_q"] for row in folds]))
    matches = [row for row in folds if row["observed_q"] == q]
    if (len(folds) != 27 or len(matches) != 1 or matches[0]["early_hold"] != [0, 1]
            or matches[0]["late_hold"] != 1 or abs(q - 0.4718962805074314) > 1e-12):
        raise ValueError("Source retention or median fold changed")
    fold = "fold_0_1_1.npz"
    with np.load(source_dir / "late_result" / fold, allow_pickle=False) as full:
        full_panel = full["genes"].tolist()
    with np.load(source_dir / "compression_result" / fold, allow_pickle=False) as compact:
        input_genes = compact["input_genes"].tolist()
        output_genes = compact["output_genes"].tolist()
        if len(set(input_genes)) != 179 or len(set(output_genes)) != 128 or set(input_genes) & set(output_genes):
            raise ValueError("Source disjoint assay design changed")
        in_map = [(i, unique[g]) for i, g in enumerate(input_genes) if g in unique]
        out_map = [(i, unique[g]) for i, g in enumerate(output_genes) if g in unique]
        if not in_map or not out_map:
            raise ValueError("Empty intersection with the source assay")
        si, ti = np.array(in_map).T
        so, to = np.array(out_map).T
        operators = {}
        for key in COMPACT:
            # Missing input features make a neutral contribution to the centered update.
            axes = compact["axes_" + key][si]
            decoder = compact["decoder_" + key][:, so]
            operators[key] = (ti, to, axes, decoder)
    full_ids = np.asarray([unique[g] for g in full_panel if g in unique], dtype=int)
    if not full_ids.size or len(set(full_panel)) != 2048:
        raise ValueError("Source full-RNA panel cannot be aligned")
    operators["full_rna"] = (full_ids, full_ids, None, None)
    coverage = {"full_source": len(full_panel), "full_kept": len(full_ids), "inputs_kept": len(si),
                "outputs_kept": len(so), "missing_input_symbols": [g for g in input_genes if g not in unique],
                "missing_output_symbols": [g for g in output_genes if g not in unique],
                "output_symbols": [output_genes[i] for i in so], "source_fold": fold,
                "full_output_symbols": [names[i] for i in full_ids]}
    return data, q, operators, coverage


def encode(x, axes):
    return x if axes is None else x @ axes


def decode(z, decoder):
    return z if decoder is None else z @ decoder


def forecasts(previous, current, elapsed, horizon, root_readout, decoder, q):
    factor = q**(horizon / 36)
    denom = previous @ previous
    adaptive = float(np.clip(current @ previous / denom, 0.001, 1.0)) if denom else 1.0
    closed = current * factor
    result = {
        "carry_cut": current,
        "return_to_T0": np.zeros_like(current),
        "source_exponential_flow": closed,
        "source_direct_linear": current * (1 + (q - 1) * horizon / 36),
        "visible_direct_last_slope": current + horizon / elapsed * (current - previous),
        "visible_direct_adaptive_exponential": current * adaptive**(horizon / elapsed),
    }
    out = {name: root_readout + decode(state, decoder) for name, state in result.items()}
    # A same-information endpoint predictor can multiply the decoded displacement directly.
    out["source_direct_exponential"] = root_readout + factor * decode(current, decoder)
    return out, adaptive


def metrics(y, cut_truth, forecast, cut_estimate):
    future_error = forecast - y
    cut_error = cut_estimate - cut_truth
    endpoint_mse = np.mean(future_error**2)
    predicted_change_error = (forecast - cut_estimate) - (y - cut_truth)
    common_cut_error = (forecast - cut_truth) - (y - cut_truth)
    if not np.allclose(common_cut_error, future_error, rtol=1e-10, atol=1e-12):
        raise ValueError("Change from the same measured cut must reproduce endpoint error")
    return {"endpoint_rmse": float(np.sqrt(endpoint_mse)),
            "change_rmse": float(np.sqrt(np.mean(predicted_change_error**2))),
            "change_common_measured_cut_rmse": float(np.sqrt(np.mean(common_cut_error**2))),
            "cut_readout_rmse": float(np.sqrt(np.mean(cut_error**2))),
            "endpoint_cut_error_cross_moment": float(np.mean(future_error * cut_error))}


def run(data, q, operators, coverage, out):
    out.mkdir(parents=True, exist_ok=True)
    saved, results = {}, []
    identity_error = 0.0
    replay_error = 0.0
    for model, ages in MODEL_STAGES.items():
        timeline = [data[model, "T" + str(i)] for i in range(5)]
        if tuple(day for day, _ in timeline) != ages:
            raise ValueError(f"Target harvest days changed for {model}")
        for family, (xi, yi, axes, decoder) in operators.items():
            x0 = timeline[0][1]
            # State encoding sees only the input genes available by each cut.
            state = {i: encode(timeline[i][1][xi] - x0[xi], axes) for i in (1, 2, 3)}
            prefix = model + "__" + family
            for i in (2, 3):
                saved[f"{prefix}__state_T{i}"] = state[i]
            for a, b in ((2, 3), (2, 4), (3, 4)):
                elapsed = ages[a] - ages[a - 1]
                horizon = ages[b] - ages[a]
                pred, adaptive = forecasts(state[a - 1], state[a], elapsed, horizon, x0[yi], decoder, q)
                cut_est = x0[yi] + decode(state[a], decoder)
                truth, cut_truth = timeline[b][1][yi], timeline[a][1][yi]
                scores = {method: metrics(truth, cut_truth, y, cut_est) for method, y in pred.items()}
                tag = f"{prefix}__T{a}_T{b}"
                for name, y in pred.items():
                    saved[tag + "__" + name] = y
                saved[tag + "__cut_estimate"] = cut_est
                saved[tag + "__truth"] = truth
                saved[tag + "__cut_truth"] = cut_truth
                identity_error = max(identity_error, float(np.max(np.abs(pred["source_direct_exponential"]
                                                                   - pred["source_exponential_flow"]))))
                results.append({"model": model, "representation": family, "from": ages[a], "to": ages[b],
                                "elapsed_days": horizon, "visible_calibration_retention": adaptive,
                                "methods": scores})
            resume = state[2] * q**((ages[3] - ages[2]) / 36) * q**((ages[4] - ages[3]) / 36)
            uninterrupted = state[2] * q**((ages[4] - ages[2]) / 36)
            replay_error = max(replay_error, float(np.max(np.abs(resume - uninterrupted))))
    if identity_error > 1e-10 or replay_error > 1e-10:
        raise ValueError("Endpoint identity or interval replay failed")
    gains = []
    for model, ages in MODEL_STAGES.items():
        for family in operators:
            future = [r for r in results if r["model"] == model and r["representation"] == family
                      and r["to"] == ages[4]]
            assert len(future) == 2
            before, after = sorted(future, key=lambda r: r["from"])
            gains.append({"model": model, "representation": family,
                          "endpoint_rmse_gain_from_T3": {name: sub["endpoint_rmse"]
                              - after["methods"][name]["endpoint_rmse"] for name, sub in before["methods"].items()}})
    temp = out / "predictions.tmp.npz"
    np.savez_compressed(temp, **saved)
    temp.replace(out / "predictions.npz")
    dest = out / "scores.json"
    tmp = out / "scores.tmp.json"
    tmp.write_text(json.dumps({"retention_36d": q, "decay_per_day": -np.log(q)/36,
                               "endpoint_identity_max_abs": identity_error, "resume_max_abs": replay_error,
                               "coverage": coverage, "scores": results, "T4_obs_update": gains}, indent=2) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mouse_counts", type=Path)
    p.add_argument("bulk_source_work", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(*projections(args.mouse_counts, args.bulk_source_work), args.out)
