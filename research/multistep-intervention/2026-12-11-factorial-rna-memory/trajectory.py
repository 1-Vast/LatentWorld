"""Forecast bulk RNA across two observed intervals in C10 cultures or paired human legs."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm


SCHEDULE = {"c10": ("hours", np.array([144., 13.])),
            "muscle": ("months", np.array([9., 3.]))}


def grid(unit, history, stage, study):
    names, indices = [], []
    for name in np.unique(unit):
        idx = np.full((2, 3), -1, dtype=int)
        for h, t in np.ndindex(2, 3):
            rows = np.flatnonzero((unit == name) & (history == h) & (stage == t))
            if len(rows) > 1:
                raise ValueError(f"Duplicate sample for {name}, history {h}, stage {t}")
            if len(rows):
                idx[h, t] = rows.item()
        if (idx >= 0).all():
            names.append(name)
            indices.append(idx)
        elif study == "c10":
            raise ValueError(f"Incomplete C10 label block {name}")
    if len(names) < 3 or (study == "c10" and len(unit) != len(names)*6):
        raise ValueError("Insufficient or invalid registration for complete label blocks")
    if study == "muscle" and len(names) != 7:
        raise ValueError(f"Source audit expected seven complete paired donors, found {names}")
    return np.asarray(names), np.stack(indices)


def field(before, after, duration, sign):
    """Fit only two condition means at each boundary. Column-vector generator."""
    d0, d1 = before[1] - before[0], after[1] - after[0]
    norm0, norm1 = np.linalg.norm(d0), np.linalg.norm(d1)
    dim = len(d0)
    omega = np.zeros((dim, dim))
    retention = 1.
    if norm0 > 1e-10:
        retention = np.clip(norm1 / norm0, .02, 1.)
        if sign is None:
            retention = np.clip((d0 @ d1) / norm0**2, .02, 1.)
        elif norm1 > 1e-10:
            u, v = d0 / norm0, d1 / norm1
            cos = np.clip(u @ v, -1., 1.)
            tangent = v - cos * u
            length = np.linalg.norm(tangent)
            if length <= 1e-10 and cos < 0:
                axis = np.eye(dim)[np.argmin(abs(u))]
                tangent = axis - (axis @ u) * u
                length = np.linalg.norm(tangent)
            if length > 1e-10:
                w = tangent / length
                omega = sign * np.arccos(cos) * (np.outer(w, u) - np.outer(u, w))
    a = np.log(retention) * np.eye(dim) + omega
    # Obtain integral_0^1 exp(t*a) dt without inverting a singular generator.
    block = np.zeros((2 * dim, 2 * dim))
    block[:dim, :dim], block[:dim, dim:] = a, np.eye(dim)
    integ = expm(block)[:dim, dim:]
    b = np.linalg.solve(integ, after.mean(0) - expm(a) @ before.mean(0))
    gen = np.zeros((dim + 1, dim + 1))
    gen[:-1, :-1], gen[:-1, -1] = a / duration, b / duration
    return gen


def propagate(z, transition):
    return z @ transition[:-1, :-1].T + transition[:-1, -1]


def fit(y, study):
    good = np.isfinite(y).all(axis=(0, 1, 2)) & (y[:, 0, 0].mean(0) > np.log(2))
    group = np.flatnonzero(good)
    if len(group) < 19:
        raise ValueError("Insufficient eligible genes for a 15-marker panel and held-out scoring")
    train = y[..., group]
    means = train.mean(0)
    center = means.mean((0, 1))
    basis = np.linalg.svd((means - center).reshape(6, -1), full_matrices=False)[2][:3].T
    latent = (means - center) @ basis
    variability = train[:, :, 1].reshape(-1, len(group)).var(0)
    marker = np.argsort(-variability, kind="stable")[:15]
    score = np.setdiff1d(np.arange(len(group)), marker)
    time_unit, durations = SCHEDULE[study]
    weights = dict(group=group, marker=marker, score=score, center=center, basis=basis,
                   means=means, marker_training_variance=variability)
    weights[time_unit] = durations
    for method, sign in (("ls_isotropic", None), ("isotropic", 0), ("adaptive", 1), ("reversed", -1)):
        weights["gen_" + method] = np.stack([field(latent[:, t], latent[:, t+1], interval, sign)
                                              for t, interval in enumerate(durations)])
    for k in (7, 15):
        reader = basis[marker[:k]]
        gram = reader.T @ reader
        penalty = max(np.trace(gram) / len(gram), 1e-12)
        weights[f"gain{k}"] = np.linalg.solve(gram + penalty * np.eye(len(gram)), reader.T).T
    return weights


def direct(train, start, observed, marker, saved, budget, pooled, donor=None):
    """Raw-RNA ridge with history-specific intercepts or a pooled, penalized history term."""
    means = train.mean(0)
    # Unit identity follows the study registry: C10 labels or physically paired donors.
    inputs = [(train[:, :, 0], start)]
    if pooled:
        hist = np.array([-1., 1.])[None, :, None]
        inputs.append((np.broadcast_to(hist, (*train.shape[:2], 1)),
                       np.broadcast_to(hist, (*start.shape[:2], 1))))
    if budget:
        obs = observed if donor is None else observed[donor]
        inputs.append((train[:, :, 1, :][..., marker[:budget]], obs[..., :budget]))
    tx, vx, scales = [], [], []
    for source, test in inputs:
        ave = source.mean(axis=(0, 1)) if pooled else source.mean(0)
        residual = (source - ave).reshape(-1, source.shape[-1])
        scale = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
        if scale < 1e-10:
            scale = 1.
        tx.append(residual / scale)
        vx.append((test - ave) / scale)
        scales.append(scale)
    x = np.concatenate(tx, axis=-1)
    xh = np.concatenate(vx, axis=-1)
    anchor = means[:, 1:].mean(0) if pooled else means[:, 1:]
    target = train[:, :, 1:] - anchor
    dual = np.linalg.solve(x @ x.T + np.eye(len(x)), target.reshape(len(x), -1))
    if donor is None:
        key = ("pooled_direct" if pooled else "direct") + str(budget)
        saved[key + "_x"], saved[key + "_dual"] = x, dual
        saved[key + "_scale"] = scales
    estimate = (xh @ x.T @ dual).reshape(*start.shape[:2], 2, -1)
    return estimate + anchor


def forecasts(train, start, measured, w, saved, durations):
    # Held inputs are start expression and permitted cut markers only.
    b, center, marker = (w[k] for k in ("basis", "center", "marker"))
    zstart = (start - center) @ b
    saved["z_start"] = zstart
    donor = np.array([1, 0]) if len(start) == 2 else None
    predictions = {}
    for model in ("ls_isotropic", "isotropic", "adaptive", "reversed"):
        gen0, gen1 = w["gen_" + model]
        e0, e1 = expm(durations[0] * gen0), expm(durations[1] * gen1)
        for g, t, e in zip((gen0, gen1), durations, (e0, e1)):
            np.testing.assert_allclose(expm(t * g / 2) @ expm(t * g / 2), e, rtol=1e-8, atol=1e-9)
        mid = propagate(zstart, e0)
        states = {"open": mid}
        if donor is not None:
            states["swap_delta"] = zstart + (mid - zstart)[donor]
        for k in (7, 15):
            columns = marker[:k]
            expected = center[columns] + mid @ b[columns].T
            states[f"obs{k}"] = mid + (measured[..., :k] - expected) @ w[f"gain{k}"]
            if donor is not None:
                states[f"swap_obs{k}"] = mid + (measured[donor, ..., :k] - expected) @ w[f"gain{k}"]
        for label, state in states.items():
            end = propagate(state, e1)
            name = f"{model}_{label}"
            predictions[name] = center + np.stack((state, end), axis=2) @ b.T
            saved["z_" + name] = np.stack((state, end), axis=2)
        # Exact same-information static comparator for the two open affine maps.
        unfolded = propagate(zstart, e1 @ e0)
        np.testing.assert_allclose(unfolded, propagate(mid, e1), atol=1e-9, rtol=1e-8)
    templates = np.broadcast_to(w["means"][None, :, 1:], (*start.shape[:2], 2, start.shape[-1]))
    predictions["template"] = templates
    predictions["template_plus_source_deviation"] = templates + (start - w["means"][:, 0])[:, :, None, :]
    for pooled, method in ((False, "direct"), (True, "pooled_direct")):
        for k in (0, 7, 15):
            predictions[f"{method}{k}"] = direct(train, start, measured, marker, saved, k, pooled)
            if k and donor is not None:
                predictions[f"{method}_swap{k}"] = direct(train, start, measured, marker, saved, k, pooled, donor)
    return predictions


def losses(truth, prediction):
    residual = prediction - truth
    cut, end = residual[:, 0], residual[:, 1]
    change = end - cut
    def mse(e):
        return float(np.mean(e**2))
    return dict(cut=mse(cut), endpoint=mse(end), change=mse(change),
                history_at_cut=mse(cut[1] - cut[0]), history_at_end=mse(end[1] - end[0]),
                history_by_time=mse(change[1] - change[0]))


def main(panel, out, study):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(panel, allow_pickle=False) as p:
        unit, history, stage = p["unit"].astype(str), p["history"], p["stage"]
        names, idx = grid(unit, history, stage, study)
        genes, y = p["gene"].astype(str), p["expression"]
    time_unit, durations = SCHEDULE[study]
    if len(set(genes)) != len(genes) or y.shape != (len(unit), len(genes)):
        raise ValueError("invalid expression axis")
    rows, counts = [], []
    for nheld in (1, 2):
        for fold, held in enumerate(combinations(range(len(names)), nheld)):
            te = list(held)
            tr = sorted(set(range(len(names))) - set(held))
            w = fit(np.asarray(y[idx[tr]], dtype=float), study)
            gg, marker, score = w["group"], w["marker"], w["score"]
            train = np.asarray(y[idx[tr]][..., gg], dtype=float)
            start = np.asarray(y[np.ix_(idx[te, :, 0].ravel(), gg)], dtype=float).reshape(nheld, 2, -1)
            observed = np.asarray(y[np.ix_(idx[te, :, 1].ravel(), gg[marker])], dtype=float).reshape(nheld, 2, -1)
            saved = dict(**w, train_rows=idx[tr], test_rows=idx[te], train_units=names[tr],
                         held=names[te], gene=genes[gg], markers=genes[gg[marker]], early=start,
                         observed_marker=observed, donor=np.array([1, 0]) if nheld == 2 else np.array([], int))
            pred = forecasts(train, start, observed, w, saved, durations)
            # Open the held chase scoring genes and terminal measurements only after prediction.
            truth = np.asarray(y[idx[te, :, 1:]][..., gg], dtype=float)
            if not np.isfinite(truth).all() or not np.isfinite(start).all():
                raise ValueError("Held RNA missing on training-defined support")
            for method, value in pred.items():
                saved["pred_" + method] = value
                for j, u in enumerate(names[te]):
                    risk = losses(truth[j][..., score], value[j][..., score])
                    rows.extend((nheld, fold, u, method, key, val) for key, val in risk.items())
            saved["truth"] = truth
            np.savez_compressed(out / f"held{nheld}_fold{fold}.npz", **saved)
            counts.append(dict(held=names[te].tolist(), train=names[tr].tolist(), score=len(score),
                               markers=genes[gg[marker]].tolist()))
    with (out / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("n_held", "fold", "unit", "method", "metric", "mse"))
        writer.writerows(rows)
    grouped = {}
    for n, _, u, method, metric, value in rows:
        grouped.setdefault((n, method, metric), {}).setdefault(u, []).append(value)
    macro = {}
    for (n, method, metric), units in grouped.items():
        mse = np.mean([np.mean(values) for values in units.values()])
        macro.setdefault(f"held{n}", {}).setdefault(method, {})[metric] = float(np.sqrt(mse))
    if study == "c10":
        scope = ("The 13 h schedule follows GEO titles. All terminal libraries have restimulation. "
                 "Biological numbers across destructive collections have no demonstrated physical pairing. "
                 "History-by-time compares two histories across time under a common suffix. Direct and "
                 "observation swaps are nominal-label diagnostics. Pair holdouts share training/test units "
                 "across folds. A single training unit yields history templates for centered direct ridge.")
    else:
        scope = ("Donor-matched legs, trained or untrained in period 1. Both legs trained during period 2. "
                 "Month durations are protocol intervals, not exact biopsy dates. The history-by-time contrast "
                 "compares two leg histories under common second training; no parallel no-training suffix. "
                 "Exchange keeps leg history fixed and switches donors. Average repeated pair scores within donor "
                 "before weighting the seven donors equally. Fold comparisons are dependent.")
    summary = dict(macro_rmse=macro, folds=counts, scope=scope)
    summary["duration_" + time_unit] = durations.tolist()
    if study == "muscle":
        summary["registered_complete_donors"] = names.tolist()
        summary["omitted_incomplete_donors_in_input"] = sorted(set(unit) - set(names))
        summary["heldout_fold_counts"] = {str(n): len(list(combinations(names, n))) for n in (1, 2)}
        # Every donor has the same six possible replacement donors in the pair holdouts.
        swap_gains = {}
        for (n, method, metric), unit_scores in grouped.items():
            if n != 2 or "_swap" not in method:
                continue
            own = method.replace("_swap_delta", "_open").replace("_swap_obs", "_obs").replace("_swap", "")
            gain = {}
            for u, swapped in unit_scores.items():
                matched = grouped[n, own, metric][u]
                if len(swapped) != len(names) - 1 or len(matched) != len(swapped):
                    raise ValueError(f"Incomplete comparison partners for {u}")
                gain[u] = float(np.mean(np.asarray(swapped) - matched))
            swap_gains.setdefault(own, {})[metric] = {
                "mean_swap_minus_own_mse": float(np.mean(list(gain.values()))), "by_donor": gain}
        summary["matched_donor_swap_contrasts"] = swap_gains
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")


def verify(panel, out, study):
    """Replay stored weights and observations without fitting. Score sealed predictions."""
    with np.load(panel, allow_pickle=False) as data:
        names, idx = grid(data["unit"].astype(str), data["history"], data["stage"], study)
        y = data["expression"]
    time_unit, durations = SCHEDULE[study]
    with (out / "scores.csv").open(newline="") as f:
        ledger = {(int(r["n_held"]), int(r["fold"]), r["unit"], r["method"], r["metric"]):
                  float(r["mse"]) for r in csv.DictReader(f)}
    matches = 0
    paths = 0
    for n in (1, 2):
        for i, test in enumerate(combinations(range(len(names)), n)):
            te = list(test)
            tr = sorted(set(range(len(names))) - set(te))
            with np.load(out / f"held{n}_fold{i}.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f[time_unit], durations)
                np.testing.assert_array_equal(f["train_rows"], idx[tr])
                np.testing.assert_array_equal(f["test_rows"], idx[te])
                train = np.asarray(y[idx[tr]], dtype=float)
                group = np.flatnonzero(np.isfinite(train).all(axis=(0, 1, 2))
                                       & (train[:, 0, 0].mean(0) > np.log(2.)))
                np.testing.assert_array_equal(group, f["group"])
                ranking = train[:, :, 1][..., group].reshape(-1, len(group)).var(0)
                m = np.argsort(-ranking, kind="stable")[:15]
                np.testing.assert_array_equal(m, f["marker"])
                score = np.setdiff1d(np.arange(len(group)), m)
                np.testing.assert_array_equal(score, f["score"])
                raw = np.asarray(y[idx[te]][..., group], dtype=float)
                truth = raw[:, :, 1:]
                np.testing.assert_allclose(truth, f["truth"])
                basis, center = f["basis"], f["center"]
                z0 = (raw[:, :, 0] - center) @ basis
                np.testing.assert_allclose(z0, f["z_start"])
                for model in ("ls_isotropic", "isotropic", "adaptive", "reversed"):
                    first, second = f["gen_" + model]
                    maps = [expm(durations[0] * first), expm(durations[1] * second)]
                    def apply(z, mat):
                        return np.einsum("ij,...j->...i", mat[:3,:3], z) + mat[:3,3]
                    zc = apply(z0, maps[0])
                    states = {"open": zc}
                    if n == 2:
                        states["swap_delta"] = z0 + (zc - z0)[::-1]
                    for k in (7, 15):
                        panel_cut = raw[:, :, 1][..., m[:k]]
                        forecast_cut = center[m[:k]] + zc @ basis[m[:k]].T
                        for perm in ([False, True] if n == 2 else [False]):
                            obs = panel_cut[::-1] if perm else panel_cut
                            key = ("swap_obs" if perm else "obs") + str(k)
                            states[key] = zc + (obs - forecast_cut) @ f[f"gain{k}"]
                    for tag, z in states.items():
                        method = model + "_" + tag
                        # Two unequal subintervals must compose to either study's full interval.
                        early = 4. if study == "c10" else 1.
                        end = apply(apply(z, expm(early * second)), expm((durations[1] - early) * second))
                        traj = np.stack((z, end), axis=2)
                        np.testing.assert_allclose(traj, f["z_" + method], rtol=1e-7, atol=1e-8)
                        np.testing.assert_allclose(center + traj @ basis.T, f["pred_" + method],
                                                   rtol=1e-7, atol=1e-8)
                        paths += 1
                for key in f.files:
                    if not key.startswith("pred_"):
                        continue
                    value = f[key]
                    for j, name in enumerate(names[te]):
                        r = (value[j] - truth[j])[..., score]
                        c, e = r[:, 0], r[:, 1]
                        delta = e - c
                        errors = (c, e, delta, c[1]-c[0], e[1]-e[0], delta[1]-delta[0])
                        for metric, errors_at_t in zip(("cut", "endpoint", "change", "history_at_cut",
                                                       "history_at_end", "history_by_time"), errors):
                            np.testing.assert_allclose(np.mean(errors_at_t**2),
                                                       ledger[n, i, name, key[5:], metric])
                            matches += 1
    if matches != len(ledger):
        raise ValueError("Score ledger did not match fold archives")
    if study == "muscle":
        summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
        np.testing.assert_array_equal(summary["registered_complete_donors"], names)
        for own, metrics in summary["matched_donor_swap_contrasts"].items():
            if own.endswith("_open"):
                swapped = own.replace("_open", "_swap_delta")
            elif "_obs" in own:
                swapped = own.replace("_obs", "_swap_obs")
            else:
                offset = len(own.rstrip("0123456789"))
                swapped = own[:offset] + "_swap" + own[offset:]
            for metric, record in metrics.items():
                checks = {}
                for u in names:
                    differences = [v - ledger[n, i, name, own, m]
                                   for (n, i, name, method, m), v in ledger.items()
                                   if n == 2 and name == u and m == metric and method == swapped]
                    if len(differences) != len(names) - 1:
                        raise ValueError("Not all paired held donors were represented")
                    checks[u] = float(np.mean(differences))
                    np.testing.assert_allclose(checks[u], record["by_donor"][u], atol=1e-12)
                np.testing.assert_allclose(np.mean(list(checks.values())), record["mean_swap_minus_own_mse"])
    scope = ("Source, marker and score support, nominal-label exchanges, semigroup propagation and "
             "stored predictions' risks. Physical pairing is unverified." if study == "c10" else
             "Source, marker and score support, within-leg-history donor exchanges, semigroup propagation "
             "and stored predictions' risks. Both legs have the same second training schedule.")
    report = dict(replayed_flow_paths=paths, reproduced_score_rows=matches, scope=scope)
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--study", choices=tuple(SCHEDULE), default="c10")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if args.verify_only:
        verify(args.panel, args.out, args.study)
    else:
        main(args.panel, args.out, args.study)
