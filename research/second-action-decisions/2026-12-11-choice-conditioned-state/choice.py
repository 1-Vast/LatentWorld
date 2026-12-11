"""Measure whether a saved RNA state changes a replicated physical second-drug choice."""

import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np


ARCHIVES = {
    "3d3c8635271629c9506838793c5027025107f5479cada3881f57f47bdfa92f93",
    "c5b9fbabf03319de8c3ab57a631fcd17eb89e4109c60c335e88b7ab3aab88365",
}
PATHS = (
    ("ec2", "vdc3"),
    ("vdc2", "ec2", "vdc3"),
    ("vdc1", "vdc2", "ec2", "vdc3"),
)
PAIR = ("PFI-4", "FX-11")
TOL = 1e-12
CONFIGS = [("common", "", 1.0)] + list(product(("rna", "native"), ("linear", "gaussian"), (0.1, 1.0)))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def signed(values):
    return (values > TOL).astype(int) - (values < -TOL).astype(int)


def loss(scores, margin):
    return 0.5 * (np.abs(margin) - signed(scores) * margin)


def slope(x, y):
    gram = x @ x.T
    penalty = max(float(gram.trace() / len(x)), 1e-12)
    return x.T @ np.linalg.solve(gram + penalty * np.eye(len(x)), y)


def kernel(train, query, kind):
    # Equal weight per observed visit after training-only gene standardization.
    mean = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 0.15)
    x = ((train - mean) / scale).reshape(len(train), -1)
    q = ((query - mean) / scale).reshape(len(query), -1)
    k, cross = x @ x.T / x.shape[1], q @ x.T / x.shape[1]
    if kind == "gaussian":
        base = np.maximum(np.diag(k)[:, None] + np.diag(k) - 2 * k, 0)
        other = np.maximum((q * q).mean(1)[:, None] + np.diag(k) - 2 * cross, 0)
        positive = base[np.triu_indices(len(x), 1)]
        width = np.median(positive[positive > TOL]) if np.any(positive > TOL) else 1.0
        k, cross = np.exp(-base / width), np.exp(-other / width)
    columns, grand = k.mean(0), k.mean()
    return k - columns - k.mean(1)[:, None] + grand, cross - columns - cross.mean(1)[:, None] + grand


def direct_tables(native, rna, response, test_native, test_rna):
    baseline = float(response.mean())
    results = {CONFIGS[0]: np.full(len(test_rna), baseline)}
    for name, train, query in (("rna", rna, test_rna), ("native", native, test_native)):
        for kind in ("linear", "gaussian"):
            gram, cross = kernel(train, query, kind)
            strength = max(float(gram.trace() / len(gram)), TOL)
            for multiplier in (0.1, 1.0):
                dual = np.linalg.solve(gram + multiplier * strength * np.eye(len(gram)), response - baseline)
                results[name, kind, multiplier] = baseline + cross @ dual
    return results


def direct(native, rna, response, test_native, test_rna):
    validation = []
    for held in range(len(response)):
        train = np.arange(len(response)) != held
        candidates = direct_tables(native[train], rna[train], response[train], native[~train], rna[~train])
        validation.append([candidates[c].item() for c in CONFIGS])
    value = np.asarray(validation)
    regret = loss(value, response[:, None]).mean(0)
    squared = ((value - response[:, None]) ** 2).mean(0)
    order = sorted(range(len(CONFIGS)), key=lambda i: (regret[i], squared[i], i))
    selected = CONFIGS[order[0]]
    fitted = direct_tables(native, rna, response, test_native, test_rna)
    return (fitted[selected], fitted["rna", "linear", 1.0], fitted["native", "linear", 1.0],
            selected, np.stack((regret, squared), axis=1))


def fit_fold(native, rna, margin, test_native, test_rna, stages):
    """Only training functional labels reach this function. Held RNA enters at its declared visit."""
    n_visits, width = native.shape[1:]
    mean = native.mean(0)
    z = native - mean
    held = test_native - mean
    common = margin.mean()
    terminal = slope(z[:, -1], margin - common)
    transition = np.stack([np.eye(width) + slope(z[:, j], z[:, j + 1] - z[:, j])
                           for j in range(n_visits - 1)])
    direction = np.empty((n_visits, width))
    direction[-1] = terminal
    for j in reversed(range(n_visits - 1)):
        direction[j] = transition[j] @ direction[j + 1]
    observed_value = common + np.einsum("nsd,sd->ns", held, direction)
    forecast = [held[:, 0]]
    fixed = held[:, 0] @ terminal
    fixed_slopes = []
    for j, matrix in enumerate(transition):
        forecast.append(forecast[-1] @ matrix)
        local = z[:, j] @ terminal
        rho = 1.0 + float(slope(local[:, None], z[:, j + 1] @ terminal - local).item())
        fixed = fixed * rho
        fixed_slopes.append(rho)
    forecast = np.stack(forecast, axis=1)
    open_value = common + forecast[:, -1] @ terminal
    base = held[:, 0]
    open_increment = forecast[:, -1] - base
    end_increment = held[:, -1] - base
    scores = {
        "common": np.full(len(held), common),
        "open": open_value,
        "skip": common + base @ terminal,
        "swap_open_displacement": common + (base + open_increment[::-1]) @ terminal,
        "fixed_terminal_axis_open": common + fixed,
        "observed_cut": observed_value[:, -1],
        "swap_measured_displacement": common + (base + end_increment[::-1]) @ terminal,
    }
    policy = {}
    validation = {}
    for j, stage in enumerate(stages):
        available = slice(0, j + 1)
        selected, raw, compressed, config, val = direct(native[:, available], rna[:, available], margin,
                                                         test_native[:, available], test_rna[:, available])
        policy[stage] = config
        validation[stage] = val
        if j == 0:
            scores.update(direct_origin=selected, direct_origin_rna_fixed=raw, direct_origin_native_fixed=compressed)
            continue
        surprise = observed_value[:, j] - open_value
        scores.update({
            "measured_value_" + stage: observed_value[:, j],
            "origin_plus_innovation_" + stage: scores["direct_origin"] + surprise,
            "origin_plus_swapped_innovation_" + stage: scores["direct_origin"] + surprise[::-1],
            "open_plus_swapped_innovation_" + stage: open_value + surprise[::-1],
            "direct_through_" + stage: selected,
            "direct_rna_fixed_through_" + stage: raw,
            "direct_native_fixed_through_" + stage: compressed,
        })
    terminal_only = slice(-1, None)
    direct_cut, _, _, conf, val = direct(native[:, terminal_only], rna[:, terminal_only], margin,
                                         test_native[:, terminal_only], test_rna[:, terminal_only])
    scores["direct_cut_only"] = direct_cut
    policy["cut_only"] = conf
    validation["cut_only"] = val
    weights = dict(mean=mean, transition=transition, direction=direction, common=common,
                   fixed_slopes=fixed_slopes, held_states=held, open_states=forecast,
                   observed_value=observed_value, direct_origin=scores["direct_origin"])
    return scores, weights, policy, validation


def supported(reps, pair_ids):
    minima = reps.min(1, keepdims=True)
    winners = reps.argmin(1)
    unique = (np.abs(reps - minima) <= TOL).sum(1) == 1
    stable = unique.all(1) & (winners == winners[:, :1]).all(1)
    return stable & np.isin(winners[:, 0], pair_ids), winners[:, 0]


def score_methods(pred, held, margin, strong, winners, pair_reps, ids):
    target = margin[held]
    strong_pair = strong[held].all(1) & (winners[held[:, 0]] != winners[held[:, 1]])
    sign_reps = signed(pair_reps)
    pair_stable = (sign_reps != 0).all(1) & (sign_reps == sign_reps[:, :1]).all(1)
    two_pair = pair_stable[held].all(1) & (target[:, 0] * target[:, 1] < 0)
    ref = pred["common"]
    report = {}
    for name, value in pred.items():
        err = loss(value, target)
        benefit = loss(ref, target) - err
        strict = (signed(value) * signed(target) == 1).all(1)
        orient = signed(value[:, 0] - value[:, 1]) * signed(target[:, 0] - target[:, 1])
        report[name] = {
            "regret": float(err.mean()), "margin_rmse": float(np.sqrt(np.mean((value - target) ** 2))),
            "regret_recovered_vs_common": float(np.maximum(benefit, 0).mean()),
            "regret_added_vs_common": float(np.maximum(-benefit, 0).mean()),
            "changed_vs_common": int((signed(value) != signed(ref)).sum()),
            "strict_full_supported": int(strict[strong_pair].sum()),
            "direction_full_supported": int((orient[strong_pair] == 1).sum()),
            "strict_two_drug_supported": int(strict[two_pair].sum()),
            "regret_by_lineage": {str(g): float(err[held == i].mean()) for i, g in enumerate(ids)},
        }
    return report, dict(folds=len(held), held_predictions=int(held.size), full_menu_reversals=int(strong_pair.sum()),
                        full_menu_reversal_lineages=ids[np.unique(held[strong_pair])].tolist(),
                        two_drug_reversals=int(two_pair.sum()))


def archive_panel(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in ARCHIVES:
        raise ValueError("Expected a previously verified CHLA-9 population archive")
    with np.load(path, allow_pickle=False) as packed:
        d = {k: packed[k] for k in ("lineage", "phase", "start", "mid", "samples", "static_z", "rna",
                                     "observed", "replicates", "action_id", "action_concentration")}
    rows = np.flatnonzero(d["phase"] == 4)
    rows = rows[np.argsort(d["lineage"][rows])]
    ids = d["lineage"][rows]
    np.testing.assert_array_equal(ids, np.arange(1, 8))
    np.testing.assert_array_equal(d["samples"][d["mid"][rows]], [f"vdc3.{i}" for i in ids])
    np.testing.assert_array_equal(d["samples"][d["start"][rows]], [f"ec2.{i}" for i in ids])
    pair_ids = [int(np.flatnonzero(d["action_id"] == drug).item()) for drug in PAIR]
    reps = d["replicates"][rows]
    if reps.shape != (7, 48, 3) or d["static_z"].shape != (73, 8) or d["observed"].sum() != 2033:
        raise ValueError("Coverage differs from the registered population archive")
    observed = reps[:, pair_ids[1]] - reps[:, pair_ids[0]]
    expected = [.24963163130194121, .26704950223522217, -.41366904847128544, .04732071463608908,
                -.24837014903231455, -.3728265503894806, -.29950058380382033]
    np.testing.assert_allclose(observed.mean(1), expected, atol=1e-10, rtol=0)
    stable, winners = supported(reps, pair_ids)
    info = dict(archive_sha256=digest, actions=[dict(name=k, numeric_dose=float(d["action_concentration"][a]))
                                                for a, k in zip(pair_ids, PAIR)],
                native_dimensions=8, measured_genes=2033, technical_reads=3, full_menu_size=48)
    return d, observed, stable, winners, info


def path_panel(d, stages):
    lookup = {str(name): row for row, name in enumerate(d["samples"])}
    ids = np.array([g for g in range(1, 8) if all(f"{s}.{g}" in lookup for s in stages)])
    rows = np.array([[lookup[f"{s}.{g}"] for s in stages] for g in ids])
    return ids, rows, d["static_z"][rows], d["rna"][:, d["observed"]][rows].astype(float)


def run(panel, output):
    d, pair_reps, stable, winners, info = archive_panel(panel)
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(source=info, paths={})
    for stages in PATHS:
        key = "_".join(stages)
        dest = output / key
        dest.mkdir(exist_ok=True)
        ids, sample_rows, native, rna = path_panel(d, stages)
        margin = pair_reps[ids - 1].mean(1)
        assert np.isfinite(native).all() and np.isfinite(rna).all()
        held = np.array(list(combinations(range(len(ids)), 2)))
        predictions = {}
        moments = []
        for k, test in enumerate(held):
            tr = np.setdiff1d(np.arange(len(ids)), test)
            scores, weights, policy, validation = fit_fold(native[tr], rna[tr], margin[tr], native[test], rna[test], stages)
            for name, values in scores.items():
                predictions.setdefault(name, []).append(values)
            moments.append(weights["observed_value"])
            np.savez_compressed(dest / f"fold_{k:02}.npz", **weights, train_ids=ids[tr], held_ids=ids[test],
                                train_sample_rows=sample_rows[tr], held_sample_rows=sample_rows[test],
                                **{"validation_" + name: value for name, value in validation.items()})
            write_json(dest / f"direct_{k:02}.json", policy)
        pred = {name: np.stack(values) for name, values in predictions.items()}
        scores, coverage = score_methods(pred, held, margin, stable[ids - 1], winners[ids - 1], pair_reps[ids - 1], ids)
        temporal = {}
        moments = np.stack(moments)
        for j, stage in enumerate(stages):
            err = moments[:, :, j] - moments[:, :, -1]
            record = {"rmse_to_observed_terminal_score": float(np.sqrt(np.mean(err ** 2)))}
            if j:
                inc = moments[:, :, j] - moments[:, :, j - 1]
                record.update(innovation_rms=float(np.sqrt(np.mean(inc ** 2))),
                              measured_update_changed_choice=int((signed(moments[:, :, j]) != signed(moments[:, :, j - 1])).sum()))
            temporal[stage] = record
        # Historical uniform-policy floor uses outcomes for scoring only.
        floor = min(loss(np.ones_like(margin), margin).mean(), loss(-np.ones_like(margin), margin).mean())
        counts = dict(coverage, lineages=ids.tolist(), hindsight_uniform_regret=float(floor))
        yes = "origin_plus_innovation_vdc3"
        open_comparators = ("common", "direct_origin", "skip", "swap_open_displacement")
        observed_comparators = ("common", "direct_origin", "observed_cut", "direct_through_vdc3",
                                "origin_plus_swapped_innovation_vdc3")
        def wins(method, comparators, reversals):
            return bool(all(scores[method]["regret"] < scores[c]["regret"] - TOL for c in comparators) and
                        all(scores[method]["strict_full_supported"] > scores[c]["strict_full_supported"] for c in reversals))
        kept = dict(open= wins("open", open_comparators, ("common", "swap_open_displacement")),
                    origin_preserving_update=wins(yes, observed_comparators, ("common", observed_comparators[-1])))
        np.savez_compressed(dest / "policies.npz", **pred, held=held, lineage=ids, pair_reps=pair_reps[ids - 1],
                            strong=stable[ids - 1], winner=winners[ids - 1])
        summary["paths"][key] = dict(stages=list(stages), support=counts, scores=scores, checkpoints=temporal,
                                     prespecified_decision=kept)
    write_json(output / "scores.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.panel, args.out)
