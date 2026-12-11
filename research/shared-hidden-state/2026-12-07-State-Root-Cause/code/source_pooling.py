"""Hold the original Ridge design fixed while changing which sources train each gene."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

from readout import matrices, metadata, read, summary, write_csv


def fit_columns(design, target, weights, penalty, keep, columns):
    train = design[keep]
    weighted = train * weights[keep, None]
    return np.linalg.solve(train.T @ weighted + penalty, weighted.T @ target[keep][:, columns])


def state_hat_trace(gram, penalty):
    return float(np.trace(np.linalg.solve(gram + penalty, gram)))


def match_penalty(design, weights, keep, penalty, target_df):
    train = design[keep]
    gram = train.T @ (train * weights[keep, None])

    def at(scale):
        scaled = penalty * scale
        scaled[0, 0] = penalty[0, 0]
        return scaled

    scale = brentq(lambda value: state_hat_trace(gram, at(value)) - target_df, 1e-5, 1e5)
    matched = at(scale)
    return matched, float(scale), state_hat_trace(gram, matched), state_hat_trace(gram, penalty)


def run(args):
    sys.path.insert(0, str(args.prior / "code"))
    import probe
    from prepare import save

    prior = args.prior / "evidence"
    manifest_path = prior / "split_manifest.json"
    config_path = prior / "development-final/configs.json"
    frozen = read(prior / "frozen_config.json")
    assert probe.digest(manifest_path) == frozen["split_sha256"]
    assert probe.digest(config_path) == frozen["probe_config_sha256"]
    manifest = read(manifest_path)
    alpha = read(config_path)["R1b"]["S4"]["alpha"]
    records, replay_errors, effective_df = [], {}, {}
    for label in ("development-final", "historical-7", "historical-17", "historical-29"):
        folder = prior / label
        seed = read(folder / "scores.json")["seed"]
        data, rows, groups, _, schedule, embeddings, origin, target = matrices(
            folder / "predictions.npz", manifest, probe)
        mask = data["mask"]
        studies = np.array([row["background_id"] for row in rows])
        fit = data["role"] == "fit"
        eval_rows = np.flatnonzero(~fit & data["matched"])
        encoder = probe.fit_set_features(embeddings, seed)
        features = np.c_[schedule, np.stack([encoder(embeddings[row["source_id"]]) for row in rows])]
        labels = np.c_[origin, target-origin]
        model = probe.Ridge(features[fit], labels[fit], groups[fit], alpha, schedule.shape[1])
        design = model.design(features)
        weights = np.zeros(len(rows))
        weights[fit] = probe.weights(groups[fit])
        weights *= fit.sum() / weights.sum()
        penalty = np.full(design.shape[1], alpha, dtype=float)
        penalty[0] = 1e-8
        penalty[1:1+schedule.shape[1]] = alpha*0.1
        penalty = np.diag(penalty)
        pooled_df = state_hat_trace(design[fit].T @ (design[fit] * weights[fit, None]), penalty)
        effective_df[label] = {"pooled": pooled_df, "sources": {}}
        n_genes = origin.shape[1]
        tiled_mask = np.tile(mask, (1, 2))
        mask_patterns, membership = np.unique(tiled_mask[fit].T, axis=0, return_inverse=True)
        masked_coef = np.zeros_like(model.coef)
        for i, pattern in enumerate(mask_patterns):
            if not pattern.any():
                continue
            use = fit.copy()
            use[fit] = pattern
            columns = membership == i
            masked_coef[:, columns] = fit_columns(design, labels, weights, penalty, use, columns)
        pooled_x, pooled_delta = np.split(model(features), 2, axis=1)
        masked_x, masked_delta = np.split(design @ masked_coef, 2, axis=1)
        replay = np.max(np.abs(pooled_x + pooled_delta - data["R1b_S4"]))
        assert replay < 2e-6
        replay_errors[label] = float(replay)
        common_panel = mask.all(0)
        for study in sorted(set(studies)):
            study_rows = studies == study
            study_eval = eval_rows[study_rows[eval_rows]]
            panel = mask[study_rows][0]
            np.testing.assert_array_equal(mask[study_rows], np.broadcast_to(panel, mask[study_rows].shape))
            keep = fit & study_rows
            study_coef = fit_columns(design, labels, weights, penalty, keep, np.tile(panel, 2))
            local_x, local_delta = np.split(design[study_eval] @ study_coef, 2, axis=1)
            matched, scale, matched_df, fixed_df = match_penalty(design, weights, keep, penalty, pooled_df)
            equal_coef = fit_columns(design, labels, weights, matched, keep, np.tile(panel, 2))
            equal_x, equal_delta = np.split(design[study_eval] @ equal_coef, 2, axis=1)
            assert abs(matched_df - pooled_df) < 1e-8
            pool_matched, pool_scale, pool_matched_df, _ = match_penalty(design, weights, fit, penalty, fixed_df)
            pool_equal_coef = fit_columns(design, labels, weights, pool_matched, fit, np.tile(panel, 2))
            pool_equal_x, pool_equal_delta = np.split(design[study_eval] @ pool_equal_coef, 2, axis=1)
            assert abs(pool_matched_df - fixed_df) < 1e-8
            effective_df[label]["sources"][study] = {
                "fitting_edges": int(keep.sum()), "fixed_penalty_df": fixed_df, "matched_df": matched_df,
                "penalty_scale": scale, "pooled_source_df": pool_matched_df, "pooled_penalty_scale": pool_scale,
            }
            panel_preds = {
                "common": data["R1b_T1"][study_eval][:, panel],
                "original": (pooled_x + pooled_delta)[study_eval][:, panel],
                "observed_origin": (origin + pooled_delta)[study_eval][:, panel],
                "masked_direct": (masked_x + masked_delta)[study_eval][:, panel],
                "masked_anchored": (origin + masked_delta)[study_eval][:, panel],
                "source_only_direct": local_x + local_delta,
                "source_only_anchored": origin[study_eval][:, panel] + local_delta,
                "source_matched_df_direct": equal_x + equal_delta,
                "source_matched_df_anchored": origin[study_eval][:, panel] + equal_delta,
                "pooled_source_df_direct": pool_equal_x + pool_equal_delta,
                "pooled_source_df_anchored": origin[study_eval][:, panel] + pool_equal_delta,
            }
            expected = target[study_eval][:, panel]
            for gene_set, columns in (("all_measured", panel), ("shared", common_panel),
                                      ("source_exclusive", panel & ~common_panel)):
                assert columns.any()
                losses = {arm: np.mean((prediction[:, columns[panel]] - expected[:, columns[panel]])**2, axis=1)
                          for arm, prediction in panel_preds.items()}
                for i, edge in enumerate(study_eval):
                    records.append(dict(metadata(rows[edge]), seed=seed, run=label, gene_set=gene_set,
                                        genes=int(columns.sum()), **{arm: float(mse[i]) for arm, mse in losses.items()}))
    args.out.mkdir(exist_ok=False, parents=True)
    write_csv(args.out / "per_edge.csv", records)
    metrics = list(panel_preds)
    result = {"split_sha256": frozen["split_sha256"], "replay_errors": replay_errors,
              "effective_df": effective_df, "mse": {}}
    for gene_set in ("all_measured", "shared", "source_exclusive"):
        subset = [row for row in records if row["gene_set"] == gene_set]
        development = [row for row in subset if row["run"] == "development-final"]
        historical = [row for row in subset if row["role"] == "historical_dev"]
        # Each seed provides the same rows and receives the same culture-balanced weights.
        result["mse"][gene_set] = summary(development + historical, metrics, probe)
    save(args.out / "source_pooling.json", result)
    print("R4 complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
