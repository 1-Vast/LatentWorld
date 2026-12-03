"""Independently score the frozen rollout's cross-plate 24-hour changes and 48-hour interventions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from independent_change import METRICS, adjust, stats, summarize


AUDIT_METRICS = (*METRICS, "mse_gain_clock_sham", "rmse48_gain_over_direct", "rmse48_gain_over_sham",
                 "rmse48_matched_gain_over_swap", "rmse48_gain_over_oracle")


def aligned_plates(data, rows):
    origin = data["origin_plate_ids"][rows]
    middle = data["mid_plate_ids"][rows]
    x_index = np.argsort(origin, axis=1)
    m_index = np.argsort(middle, axis=1)
    groups = {}
    layout = np.column_stack((np.take_along_axis(origin, x_index, axis=1),
                              np.take_along_axis(middle, m_index, axis=1)))
    for i, side in enumerate(layout):
        if "" not in side and len(set(side)) == 4:
            groups.setdefault(tuple(side), []).append(i)
    for side, ix in sorted(groups.items()):
        if len(ix) >= 2:
            yield list(side), rows[ix], x_index[ix], m_index[ix]


def score_layout(data, ref, stage, rows, x_idx, m_idx, layout):
    gene_names, axes = data["genes"].tolist(), data["axes"]
    x = np.take_along_axis(data["origin_plates"][rows], x_idx[..., None], axis=1)
    m = np.take_along_axis(data["mid_plates"][rows], m_idx[..., None], axis=1)
    mid_pred = np.take_along_axis(data["plate_pred24"][rows], x_idx[..., None], axis=1)
    model_drift = np.take_along_axis(data["plate_drift24"][rows], x_idx[..., None], axis=1)
    extra = np.take_along_axis(data["plate_extra24"][rows], x_idx[..., None], axis=1)
    delta_pred = mid_pred - x
    if not np.allclose(extra, delta_pred - model_drift, atol=1e-10):
        raise ValueError("Saved first-step increment does not reconcile with forecast and drift")
    true_stage_drift = ref[stage + 1] - ref[stage]
    # Keep the supplied RNA clock fixed for the sham. The stage constant gets the observed stage.
    by_gene = stats(x, m, delta_pred, model_drift)
    by_axis = stats(x @ axes, m @ axes, delta_pred @ axes, model_drift @ axes)
    actual = m.mean(axis=1, keepdims=True) - x[:, ::-1]
    for obs, drift, metric in ((actual, true_stage_drift, by_gene),
                               (actual @ axes, true_stage_drift @ axes, by_axis)):
        metric["mse_gain_clock_sham"] = metric["mse_gain_stage"].copy()
        metric["mse_gain_stage"] = ((obs - drift) ** 2).mean(axis=(0, 1)) - metric["mse_model"]

    y = data["y"][rows]
    error = {k: np.sqrt(((data[k][rows] - y) ** 2).mean(axis=-1)) for k in ("open", "direct", "sham", "oracle")}
    axis_error = np.sqrt(((data["no_axis"][rows] - y[:, None]) ** 2).mean(axis=-1))
    use_swap = np.isin(data["swap_receiver"], rows) & np.isin(data["swap_source"], rows)
    receiver = data["swap_receiver"][use_swap]
    swap_error = np.sqrt(((data["swap_each"][use_swap] - data["y"][receiver]) ** 2).mean(axis=-1))
    swap_n = len(swap_error)
    if swap_n != len(rows) * (len(rows) - 1):
        raise ValueError("Missing same-stage, same-layout swap for a scored pair")
    direct_gain, sham_gain, oracle_gain = (float((error[k] - error["open"]).mean())
                                          for k in ("direct", "sham", "oracle"))
    swap_gain = float(swap_error.mean() - error["open"].mean())
    metrics = {key: float(by_gene[key].mean()) for key in (*METRICS, "mse_gain_clock_sham")}
    metrics.update(rmse48_gain_over_direct=direct_gain, rmse48_gain_over_sham=sham_gain,
                   rmse48_matched_gain_over_swap=swap_gain, rmse48_gain_over_oracle=oracle_gain)
    return dict(culture=str(data["groups"][rows[0]]), start_h=int(data["start_hours"][rows[0]]),
                end_h=int(data["start_hours"][rows[0]]) + 24, n=len(rows), n_pairs_for_swap=swap_n,
                plate_ids=layout, ids=data["ids"][rows].tolist(), donors=data["donors"][rows].tolist(),
                gene_metrics={key: value.tolist() for key, value in by_gene.items()},
                axis_metrics={key: value.tolist() for key, value in by_axis.items()},
                mean_gene_metrics=metrics,
                leading_axis_genes=[[dict(gene=gene_names[i], loading=float(v[i]))
                                     for i in np.argsort(-np.abs(v), kind="stable")[:8]] for v in axes.T],
                rmse48={key: float(value.mean()) for key, value in error.items()},
                rmse48_matched_gain_over_swap=swap_gain,
                rmse48_axis_ablation_gain=(axis_error - error["open"][:, None]).mean(0).tolist())


def analyze(model_runs, bootstrap, seed):
    records, inputs = [], []
    for path in sorted(model_runs.glob("cuomo/*/test.npz")):
        model_path = path.with_name("open_model.npz")
        with np.load(path, allow_pickle=False) as file, np.load(model_path, allow_pickle=False) as model:
            data = {key: file[key] for key in file.files}
            ref = model["reference"]
            if not np.allclose(data["axes"], model["axes"]):
                raise ValueError(f"Frozen model and exported axes differ in {path}")
        for stage in np.unique(data["stage"]):
            rows = np.flatnonzero(data["stage"] == stage)
            if len(set(data["groups"][rows])) != 1 or len(set(data["donors"][rows])) != len(rows):
                raise ValueError(f"Expected a single culture and distinct donors in {path}")
            for layout, idx, x_idx, m_idx in aligned_plates(data, rows):
                records.append(score_layout(data, ref, stage, idx, x_idx, m_idx, layout))
        inputs.append({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, model_path)})
    if not inputs:
        raise ValueError(f"Expected cuomo/<culture>/test.npz under {model_runs}")
    n_tests = adjust(records)
    summary = summarize(records, bootstrap, seed, AUDIT_METRICS)
    summary["by_start_hour"] = {str(t): summarize([r for r in records if r["start_h"] == t], bootstrap, seed, AUDIT_METRICS)
                                for t in sorted({r["start_h"] for r in records})}
    return dict(inputs=inputs, bootstrap=bootstrap, seed=seed, family_size=n_tests, summary=summary, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    result = analyze(args.model_runs, args.bootstrap, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"family_size": result["family_size"], **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
