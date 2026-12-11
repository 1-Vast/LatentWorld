"""Frozen-representation CPU probes for the LW-MCLT-001 development gate."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from prepare import digest, save


ALPHAS = (0.1, 1, 10, 100)


def keyed_seed(*values):
    return int.from_bytes(hashlib.sha256("/".join(map(str, values)).encode()).digest()[:8], "little")


def weights(groups):
    pairs = [tuple(g) for g in groups]
    sizes = Counter(pairs)
    trajectories = Counter(g for g, _ in sizes)
    return np.array([1 / (sizes[p] * trajectories[p[0]]) for p in pairs])


def grouped(values, groups):
    return float(np.average(values, weights=weights(groups)))


def mean_losses(pred, target, mask):
    return np.sum(np.where(mask, (pred - target)**2, 0), axis=1) / mask.sum(1)


def time_key(row):
    return tuple(row[k] for k in ("background_id", "source_time_hours", "elapsed_hours", "condition_id", "event"))


def swap_indices(rows, populations, seed, history):
    output = np.full((20, len(rows)), -1, dtype=int)
    keys = [(r["role"], time_key(r), r["history_time"] if history else None) for r in rows]
    for i, item in enumerate(rows):
        def physical(row):
            a = populations[row["history_id" if history else "source_id"]]
            return a["study"], set(a["physical_samples"])

        study, samples = physical(item)
        eligible = [j for j, other in enumerate(rows)
                    if keys[j] == keys[i] and item["group_id"] != other["group_id"]
                    and other["source_canonical_donor_id"] != item["source_canonical_donor_id"]
                    and not (physical(other)[0] == study and physical(other)[1] & samples)]
        if eligible:
            rng = np.random.default_rng(keyed_seed(seed, item["source_id"], history))
            output[:, i] = rng.choice(eligible, 20)
    return output


class Ridge:
    def __init__(self, features, target, groups, alpha, schedule_columns):
        self.center = features.mean(0)
        self.scale = features.std(0)
        self.scale[self.scale < 1e-7] = 1
        x = self.design(features)
        weight = weights(groups)
        weight *= len(weight) / weight.sum()
        wx = x * weight[:, None]
        gram = x.T @ wx
        penalty = np.full(x.shape[1], alpha, dtype=float)
        penalty[0] = 1e-8
        penalty[1:1 + schedule_columns] = alpha * 0.1
        self.coef = np.linalg.solve(gram + np.diag(penalty), wx.T @ target)

    def design(self, features):
        return np.column_stack((np.ones(len(features)), (features - self.center) / self.scale))

    def __call__(self, features):
        return self.design(features) @ self.coef


def load(manifest_path, include_historical):
    frozen = json.loads(manifest_path.read_text())
    assert frozen["frozen"] is True
    source = Path(frozen["source"]) / "edges.npz"
    assert digest(source) == frozen["checksums"]["edges.npz"]
    populations = {p["population"]: p for p in frozen["populations"]}
    rows = [r for r in frozen["edges"] if r["role"] in ("fit", "development") or
            (include_historical and r["role"] == "historical_dev")]
    trajectory_start = {}
    for row in sorted(rows, key=lambda r: r["source_time_hours"]):
        trajectory_start.setdefault(row["trajectory_id"], row)
    clouds, masks = {}, {}
    with np.load(source, allow_pickle=False) as data:
        for side in ("source", "target"):
            x, valid, observed = (data[side + "_" + suffix] for suffix in ("x", "valid", "observed"))
            for row in rows:
                i, pid = row["edge_index"], row[side + "_id"]
                cloud = x[i, valid[i]].copy()
                mask = observed[i].copy()
                assert np.isfinite(cloud).all() and mask.any()
                if pid in clouds:
                    assert np.array_equal(cloud, clouds[pid]) and np.array_equal(mask, masks[pid])
                else:
                    clouds[pid], masks[pid] = cloud, mask
    for row in rows:
        start = trajectory_start[row["trajectory_id"]]
        row["history_id"], row["history_time"] = start["source_id"], start["source_time_hours"]
    return frozen, populations, rows, clouds, masks


def fit_projection(clouds, masks, train_ids, dimensions, hvg, encoded=None):
    ids = sorted(train_ids)
    x = np.concatenate([clouds[pid] for pid in ids]).astype("f8")
    measured = np.repeat(np.stack([masks[pid] for pid in ids]), [len(clouds[pid]) for pid in ids], axis=0)
    counts = measured.sum(0)
    center = np.divide((x * measured).sum(0), counts, out=np.zeros(x.shape[1]), where=counts > 0)
    centered = np.where(measured, x - center, 0)
    variance = np.divide((centered**2).sum(0), counts, out=np.zeros(x.shape[1]), where=counts > 0)
    columns = np.argsort(-variance, kind="stable")[:hvg] if hvg else np.arange(x.shape[1])
    if encoded is None:
        design = centered[:, columns]
        latent_center = np.zeros(len(columns))
        input_vectors = {pid: np.where(masks[pid], clouds[pid] - center, 0)[:, columns] for pid in clouds}
    else:
        design = np.concatenate([encoded[pid] for pid in ids]).astype("f8")
        latent_center = design.mean(0)
        design -= latent_center
        input_vectors = {pid: encoded[pid] - latent_center for pid in clouds}
    eig, vecs = eigh(design.T @ design / (len(design) - 1), subset_by_index=(design.shape[1] - dimensions, design.shape[1] - 1))
    projection = vecs[:, ::-1] / np.sqrt(np.maximum(eig[::-1], 1e-9))
    embedded = {pid: v @ projection for pid, v in input_vectors.items()}
    return embedded, dict(columns=columns.tolist(), center=center.tolist(), latent_center=latent_center.tolist(),
                          eigenvalues=eig[::-1].tolist(), projection=projection)


def summarize(embedded, seed):
    def sample(pid, n, tag):
        x = embedded[pid]
        if len(x) <= n:
            return x
        rng = np.random.default_rng(keyed_seed(seed, pid, tag))
        return x[rng.choice(len(x), n, replace=False)]

    def moments(x):
        mean = x.mean(0)
        c = x - mean
        cov = c.T @ c / max(1, len(x) - 1)
        shrunk = 0.9 * cov + 0.1 * np.diag(cov.diagonal())
        i, j = np.tril_indices(len(mean))
        return mean, np.r_[mean, cov.diagonal()], np.r_[mean, shrunk[i, j]]

    return sample, moments


def fit_set_features(embedded, seed):
    """A shared shallow permutation-invariant set encoder with frozen nonlinear units."""
    dim = next(iter(embedded.values())).shape[1]
    rng = np.random.default_rng(keyed_seed(seed, "set-feature"))
    matrix = rng.normal(size=(dim, 64)) / np.sqrt(dim)
    bias = rng.uniform(-1, 1, size=64)
    return lambda x: np.maximum(x @ matrix + bias, 0).mean(0)


def run(args):
    frozen, pop, edges, clouds, masks = load(args.manifest, args.historical)
    rows = [r for r in edges if r["source_id"] != r["history_id"]]
    # Equal-N and opposite-history arms use this same primary intersection.
    rows = [r for r in rows if len(clouds[r["source_id"]]) >= 64 and len(clouds[r["history_id"]]) >= 32]
    idx = np.arange(len(rows))
    fit = np.array([r["role"] == "fit" for r in rows])
    val = np.array([r["role"] == "development" for r in rows])
    history_eval = np.array([r["role"] == "historical_dev" for r in rows])
    assert fit.any() and val.any()
    groups = np.array([r["group_id"] for r in rows])
    sampling_groups = np.array([[r["group_id"], r["trajectory_id"]] for r in rows])
    current = [r["source_id"] for r in rows]
    target = [r["target_id"] for r in rows]
    history = [r["history_id"] for r in rows]
    train_ids = {r[k] for r in edges if r["role"] == "fit" for k in ("source_id", "target_id")}
    own_swaps = swap_indices(rows, pop, args.seed, False)
    history_swaps = swap_indices(rows, pop, args.seed, True)
    equal = (own_swaps[0] >= 0) & (history_swaps[0] >= 0)
    assert (equal & val).any() and (equal & fit).any()
    origin = np.stack([clouds[pid].mean(0, dtype="f8") for pid in current])
    outcome = np.stack([clouds[pid].mean(0, dtype="f8") for pid in target])
    observe = np.stack([masks[a] & masks[b] for a, b in zip(current, target)])
    delta = outcome - origin
    schedule_keys = sorted({time_key(r) for r, use in zip(rows, fit) if use})
    schedule = np.array([[time_key(r) == key for key in schedule_keys] for r in rows], dtype=float)
    train_scopes = defaultdict(list)
    for i in idx[fit]:
        train_scopes[time_key(rows[i])].append(i)
    assert all(time_key(r) in train_scopes for r in rows)
    common = np.array([np.average(delta[ix], axis=0, weights=weights(sampling_groups[ix]))
                       for r in rows for ix in [train_scopes[time_key(r)]]])
    specs = [("R0", 8, 128, None), ("R1a", 8, None, None), ("R1b", 16, None, None)]
    if args.embeddings:
        with np.load(args.embeddings, allow_pickle=False) as z:
            assert z["manifest_hash"].item() == digest(args.manifest)
            encoded = {str(pid): vectors[:len(clouds[str(pid)])] for pid, vectors in zip(z["population_ids"], z["x"])
                       if str(pid) in clouds}
            assert set(clouds) == set(encoded)
        specs.append(("R3", 16, None, encoded))

    records, bundles, representations, configurations, results = [], {}, {}, {}, {}
    lock = json.loads(args.lock.read_text()) if args.lock else None
    poisoned_labels_checked = 0
    for rep, dim, hvg, encoded in specs:
        embedded, repr_info = fit_projection(clouds, masks, train_ids, dim, hvg, encoded)
        representations[rep] = {key: value for key, value in repr_info.items() if key != "projection"}
        bundles[rep + "_projection"] = repr_info["projection"]
        bundles[rep + "_population_ids"] = np.asarray(sorted(embedded))
        vectors = np.zeros((len(embedded), 64, dim), dtype="f4")
        for i, pid in enumerate(sorted(embedded)):
            vectors[i, :len(embedded[pid])] = embedded[pid]
        bundles[rep + "_embeddings"] = vectors
        sample, moments = summarize(embedded, args.seed)
        set_features = fit_set_features(embedded, args.seed)
        current32 = [sample(pid, 32, "current") for pid in current]
        current64 = [sample(pid, 64, "current") for pid in current]
        history32 = [sample(pid, 32, "history") for pid in history]
        mu, diag, full = (np.stack(features) for features in zip(*(moments(x) for x in current64)))
        curr32 = np.stack([moments(x)[1] for x in current32])
        hist32 = np.stack([moments(x)[1] for x in history32])
        cloud_features = np.stack([set_features(x) for x in current64])
        arms = {"S0": schedule[:, :0], "S1": mu, "S2": diag, "S3": full, "S4": cloud_features,
                "S5": np.c_[curr32, hist32], "S7": diag, "S8": hist32}
        predictions, fitted = {"T0": origin, "T1": origin + common}, {}
        configs = {}
        choose_rows = val & equal
        for arm, signal in arms.items():
            features = np.c_[schedule, signal]
            choices = (lock[rep][arm]["alpha"],) if lock else ALPHAS
            candidates = []
            for alpha in choices:
                est = Ridge(features[fit], outcome[fit], sampling_groups[fit], alpha, schedule.shape[1])
                y = est(features)
                loss = grouped(mean_losses(y, outcome, observe)[choose_rows], sampling_groups[choose_rows])
                candidates.append((loss, alpha, y, est))
            _, alpha, predictions[arm], fitted[arm] = min(candidates, key=lambda item: (item[0], item[1]))
            configs[arm] = dict(alpha=alpha, dimensions=features.shape[1], train_labels=int(fit.sum()))
            if args.historical:
                poisoned = outcome.copy()
                poisoned[history_eval] = np.random.default_rng(keyed_seed(rep, arm, "poison")).normal(
                    0, 1, size=poisoned[history_eval].shape)
                replay = Ridge(features[fit], poisoned[fit], sampling_groups[fit], alpha, schedule.shape[1])
                np.testing.assert_array_equal(replay.coef, fitted[arm].coef)
                np.testing.assert_array_equal(replay(features)[history_eval], predictions[arm][history_eval])
                poisoned_labels_checked += int(history_eval.sum())
        configurations[rep] = configs
        swap_losses = {}
        for arm in ("S1", "S2", "S3", "S4", "S5"):
            est = fitted[arm]
            swap = history_swaps if arm == "S5" else own_swaps
            trials = []
            trial_predictions = []
            for indices in swap:
                safe = np.maximum(indices, 0)
                signal = np.c_[curr32, hist32[safe]] if arm == "S5" else arms[arm][safe]
                y = est(np.c_[schedule, signal])
                trials.append(np.where(indices >= 0, mean_losses(y, outcome, observe), np.nan))
                trial_predictions.append(y.astype("f4"))
            swap_losses[arm] = np.mean(trials, axis=0)
            bundles[rep + "_" + arm + "_swap"] = np.stack(trial_predictions)
        results[rep] = {}
        for role, role_mask in (("development", val), ("historical_dev", history_eval)):
            if not role_mask.any():
                continue
            use = role_mask & equal
            score = {}
            for arm, pred in predictions.items():
                losses = mean_losses(pred, outcome, observe)
                score[arm] = {"delta_rmse": grouped(losses[use], sampling_groups[use])**0.5}
                base = grouped(mean_losses(origin + common, outcome, observe)[use], sampling_groups[use])
                score[arm]["specific_r2"] = 1 - grouped(losses[use], sampling_groups[use]) / base if base > 1e-12 else None
                for i in idx[use]:
                    records.append(dict(representation=rep, role=role, arm=arm, edge=rows[i]["edge_index"],
                                        study=rows[i]["background_id"], group=groups[i], component=rows[i]["component"],
                                        trajectory=rows[i]["trajectory_id"], horizon=1, mse=float(losses[i]),
                                        swap_mse=float(swap_losses[arm][i]) if arm in swap_losses else "",
                                        n_cells=len(clouds[current[i]]), n_genes=int(observe[i].sum())))
            checks = {}
            for arm in ("S1", "S2", "S3", "S4"):
                pred_loss = mean_losses(predictions[arm], outcome, observe)
                own = score[arm]["delta_rmse"]
                swapped = grouped(swap_losses[arm][use], sampling_groups[use])**0.5
                comparisons = {k: 1 - own / v for k, v in (("schedule", score["S0"]["delta_rmse"]),
                    ("common", score["T1"]["delta_rmse"]), ("swap", swapped))}
                favorable = 0
                for group in set(groups[use]):
                    mask = use & (groups == group)
                    own_group = grouped(pred_loss[mask], sampling_groups[mask])
                    rivals = [grouped(mean_losses(predictions[k], outcome, observe)[mask], sampling_groups[mask])
                              for k in ("S0", "T1")]
                    favorable += own_group < min(*rivals, grouped(swap_losses[arm][mask], sampling_groups[mask]))
                checks[arm] = dict(relative_improvement=comparisons, swap_rmse=swapped,
                                   favorable_groups=int(favorable), groups=len(set(groups[use])),
                                   pass_h1=min(comparisons.values()) >= 0.03 and favorable > len(set(groups[use])) / 2)
                score[arm]["own_minus_swap_mse"] = grouped((swap_losses[arm] - pred_loss)[use], sampling_groups[use])
            results[rep][role] = dict(metrics=score, gate=checks, covered_edges=int(use.sum()), eligible_edges=int(role_mask.sum()),
                 covered_cultures=len(set(groups[use])), total_cultures=len(set(groups[role_mask])),
                 history_swap_delta_rmse=grouped(swap_losses["S5"][use], sampling_groups[use])**0.5,
                 history_comparison={"S5": score["S5"]["delta_rmse"], "S6": grouped(swap_losses["S5"][use], sampling_groups[use])**0.5,
                                      "S7": score["S7"]["delta_rmse"], "S8": score["S8"]["delta_rmse"]})
        for arm, pred in predictions.items():
            bundles[rep + "_" + arm] = pred.astype("f4")
        if rep == "R1b":
            design = (np.c_[schedule, full])[fit]
            center = design.mean(0)
            _, sv, vt = np.linalg.svd(design - center, full_matrices=False)
            query = np.c_[schedule, full][val] - center
            ranks = {}
            for rel in (max(design.shape) * np.finfo(float).eps, 1e-3, 1e-2):
                rank = int((sv > rel * sv[0]).sum())
                residual = np.linalg.norm(query - (query @ vt[:rank].T) @ vt[:rank], axis=1)
                scale = np.maximum(np.linalg.norm(query, axis=1), 1e-12)
                ranks[str(rel)] = dict(rank=rank, median_relative_residual=float(np.median(residual / scale)))
            save(args.out / "support.json", ranks)
    args.out.mkdir(parents=True, exist_ok=True)
    selected = {rep: min(results[rep]["development"]["gate"], key=lambda arm:
                    results[rep]["development"]["metrics"][arm]["delta_rmse"]) for rep in results}
    if lock:
        selected = json.loads(args.lock.with_name("scores.json").read_text())["chosen_by_representation"]
    save(args.out / "scores.json", dict(seed=args.seed, results=results, chosen_by_representation=selected,
         status="PASS" if any(results[rep]["development"]["gate"][arm]["pass_h1"] for rep, arm in selected.items()) else "FAIL",
         edges_by_role=dict(Counter(r["role"] for r in edges)), mid_to_next_by_role=dict(Counter(r["role"] for r in rows)),
         common_scored_by_role=dict(Counter(r["role"] for r, keep in zip(rows, equal) if keep)),
         swap_draws=20, heldout_label_poison_checks=poisoned_labels_checked,
         representation_selection="lowest development Delta RMSE among S1-S4 per representation"))
    save(args.out / "configs.json", configurations)
    save(args.out / "repr_manifest.json", representations)
    with (args.out / "metrics_by_group.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(args.out / "predictions.npz", **bundles, source=origin.astype("f4"), target=outcome.astype("f4"),
                        mask=observe, culture=groups, trajectory=sampling_groups[:, 1], role=[r["role"] for r in rows], matched=equal,
                        edge=[r["edge_index"] for r in rows], current_swap=own_swaps, history_swap=history_swaps)
    print(json.dumps({rep: results[rep]["development"]["gate"][arm] for rep, arm in selected.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(7, 17, 29), default=7)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.historical and not args.lock:
        parser.error("--historical requires frozen alpha choices")
    run(args)
