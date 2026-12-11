"""Evaluate atlas and temporal cut subspaces on genes unseen at runtime."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from stage_flow import load_inputs, mse


RANKS = (1, 2, 4, 8)


def feature_map(gene_symbols, geometry, catalog):
    with catalog.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    symbol = {r["gene_id"]: r["gene_symbol"] for r in records}
    position = {gene: k for k, gene in enumerate(gene_symbols)}
    with np.load(geometry, allow_pickle=False) as atlas:
        inputs = [symbol[g] for g in atlas["genes"][atlas["encoder_cols"]]]
        outputs = [symbol[g] for g in atlas["genes"][atlas["score_cols"]]]
        present = [i for i, item in enumerate(inputs) if item in position]
        input_idx = [position[inputs[i]] for i in present]
        output_idx = [position[name] for name in outputs if name in position]
        cov = atlas["cov"][np.ix_(present, present)]
    if len(set(input_idx)) != 179 or len(set(output_idx)) != 128 or set(input_idx) & set(output_idx):
        raise ValueError("Actual input and held output panels are not uniquely aligned")
    return input_idx, output_idx, cov


def decoder(z, y, alpha):
    gram = z @ z.T
    scale = max(float(np.trace(gram))/max(z.shape), 1e-8)
    return z.T @ np.linalg.solve(gram+alpha*scale*np.eye(len(z)), y)


def fit_readout(z, y):
    identity = np.arange(len(z))
    best = None
    for alpha in (0.03, 0.3, 3.0, 30.0):
        errors = []
        for i in identity:
            other = identity != i
            errors.append(mse(y[i], z[i] @ decoder(z[other], y[other], alpha)))
        if best is None or np.mean(errors) < best[0]:
            best = (np.mean(errors), alpha)
    return decoder(z, y, best[1]), best[1]


def summarize(y92, measured_cut, estimated_cut, future):
    actual_change = y92.mean(0)-measured_cut
    return {"endpoint_mse": mse(y92, future), "late_change_mse": mse(actual_change, future-estimated_cut),
            "estimated_cut_mse": mse(measured_cut, estimated_cut)}


def run(by_age, genes, samples, static, mapping, out):
    out.mkdir(parents=True, exist_ok=True)
    xi, yi, atlas_cov = feature_map(genes, static, mapping)
    _, static_axes = np.linalg.eigh(atlas_cov)
    static_axes = static_axes[:, ::-1]
    table = []
    replay = 0.0
    for i, j, k in product(range(3), repeat=3):
        groups = [np.delete(by_age[t], n, axis=0) for t, n in zip((0, 21, 57), (i, j, k))]
        learn = np.concatenate(groups, axis=0)
        root = groups[0].mean(0)
        x, y = learn[:, xi]-root[xi], learn[:, yi]-root[yi]
        first, later = groups[1].mean(0)[xi]-root[xi], groups[2].mean(0)[xi]-root[xi]
        q = float(np.clip(first @ later / (first @ first), 0.001, 1))
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        # Six measured training rows cannot identify eight target-only PCs. Use the same rank up to 4.
        pooled = vt.T
        directed = np.linalg.qr(np.column_stack((first, later)))[0]
        current = by_age[57][k]
        target = by_age[92][:, yi]
        mu = root[yi]
        output_cut = current[yi]
        arrays = {"input_genes": genes[xi], "output_genes": genes[yi], "truth": target,
                  "observed_output_cut": output_cut}
        families = {f"static_{r}": static_axes[:, :r] for r in RANKS}
        for r in (1, 2, 4):
            families[f"target_pca_{r}"] = pooled[:, :r]
        families["early_direction_1"] = directed[:, :1]
        families["stage_direction_2"] = directed
        families["full_direct"] = np.eye(len(xi))
        estimates = {"early_baseline": (mu, mu),
                     "privileged_readout_update": (output_cut, mu+q**(35/36)*(output_cut-mu))}
        selected_alpha = {}
        for label, axes in families.items():
            w, chosen = fit_readout(x @ axes, y)
            state = (current[xi]-root[xi]) @ axes
            early = mu+state @ w
            late = mu+(state*q**(35/36)) @ w
            twice = mu+((state*q**(17.5/36))*q**(17.5/36)) @ w
            replay = max(replay, float(np.max(abs(twice-late))))
            estimates[label] = early, late
            arrays[f"state_{label}"] = state
            arrays[f"axes_{label}"] = axes
            arrays[f"decoder_{label}"] = w
            selected_alpha[label] = chosen
            if label in ("stage_direction_2", "static_2", "target_pca_2", "full_direct"):
                estimates[label+"_hold"] = (early, early)
                estimated_group = mu+(later @ axes) @ w
                estimates[label+"_skip_cut"] = estimated_group, mu+(estimated_group-mu)*q**(35/36)
        assert replay < 1e-10
        scores = {tag: summarize(target, output_cut, cut, end) for tag, (cut, end) in estimates.items()}
        table.append({"held_mice_positions": [i, j, k], "q": q, "ridge": selected_alpha, "models": scores})
        np.savez_compressed(out/f"fold_{i}_{j}_{k}.npz", **arrays,
                            **{f"forecast_{tag}": np.stack((cut, end)) for tag,(cut,end) in estimates.items()})
    all_scores = {}
    for key, measures in table[0]["models"].items():
        all_scores[key] = {score.replace("_mse", "_rmse"): float(np.sqrt(np.mean([
            r["models"][key][score] for r in table
        ]))) for score in measures}
    result = {"same_action_replay_max": replay, "input_genes": genes[xi].tolist(),
              "held_readout_genes": genes[yi].tolist(), "samples": samples, "aggregate": all_scores, "folds": table}
    (out/"scores.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("soft", "archive", "static", "mapping", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(*load_inputs(args.soft, args.archive), args.static, args.mapping, args.out)
