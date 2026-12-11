"""Latent-only readout, static covariance prior, and forecast-operator transfer."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


LOADER = Path(__file__).resolve().parents[1] / "r3_remote_20261201/temporal/run.py"
SPEC = importlib.util.spec_from_file_location("frozen_cuomo", LOADER)
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)
WIDTH = 8
ALPHA = 1.0
STEPS = (0, 1, 2, 3)


def ridge(x, y, q, penalty=ALPHA):
    x0, y0 = x.mean(0), y.mean(0)
    x, q = x - x0, q - x0
    return q @ x.T @ np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), y - y0) + y0


def ordered_pairs(groups, first, last, split, complete=False):
    lookup = {(r["line"], r["day"]): r for r in groups}
    return [(r["population"], lookup[r["line"], last]["population"], r["unit"])
            for r in groups if r["split"] == split and r["day"] == first
            and (r["line"], last) in lookup
            and (not complete or all((r["line"], day) in lookup for day in STEPS))]


def unpack(rows):
    a, b, unit = zip(*rows)
    return np.asarray(a), np.asarray(b), np.asarray(unit)


def metric(pred, target, unit):
    err = np.sqrt(np.mean((pred.reshape(len(pred), -1) - target.reshape(len(target), -1))**2, axis=1))
    units = {str(u): float(err[unit == u].mean()) for u in sorted(set(unit))}
    return {"rmse": float(np.mean(list(units.values()))), "units": units}


def standardized(x, train):
    return (x - x[train].mean(0)) / x[train].std(0).clip(min=0.05) / np.sqrt(x.shape[1])


def latent_readout(groups, cells, rna, encoder):
    receipt = json.loads((encoder / "result.json").read_text())
    assert receipt["archive_sha256"] == DATA.ARCHIVE_HASH
    representations = {"rna": rna}
    for name, checksum in receipt["checkpoint_sha256"].items():
        path = encoder / name
        assert DATA.digest(path) == checksum
        with np.load(path, allow_pickle=False) as weights:
            values = []
            for cloud in cells:
                x = (cloud / np.log(2) - weights["center"]) / weights["scale"]
                z = np.tanh(x @ weights["w1"] + weights["b1"]) @ weights["w2"] + weights["b2"]
                values.append(z.mean(0))
        representations[path.stem] = np.stack(values)
    train_pop = np.array([r["population"] for r in groups if r["split"] == "train" and r["day"] == 0])
    _, _, v = np.linalg.svd(rna[train_pop] - rna[train_pop].mean(0), full_matrices=False)
    representations["pca12"] = rna @ v[:12].T
    representations["random12"] = rna @ np.linalg.qr(np.random.default_rng(7).normal(size=(rna.shape[1], 12)))[0]
    rows = {}
    for last in (1, 2, 3):
        src, tgt, _ = unpack(ordered_pairs(groups, 0, last, "train", complete=True))
        query, actual, unit = unpack(ordered_pairs(groups, 0, last, "test", complete=True))
        x = standardized(rna, src)
        # Reduced-rank ridge on one shared source and the same three endpoints.
        all_targets = [unpack(ordered_pairs(groups, 0, day, "train", complete=True))[1] for day in (1, 2, 3)]
        y = np.column_stack([rna[a] for a in all_targets])
        xt = x[src] - x[src].mean(0)
        left, singular, right = np.linalg.svd(xt, full_matrices=False)
        transformed = singular[:, None] / np.sqrt(singular[:, None]**2 + ALPHA) * (left.T @ (y - y.mean(0)))
        u, spectrum, _ = np.linalg.svd(transformed, full_matrices=False)
        directions = right.T @ (u[:, :12] / np.sqrt(singular[:, None]**2 + ALPHA))
        svd_scores = (x - x[src].mean(0)) @ directions
        result = {"stage_mean": metric(np.broadcast_to(rna[tgt].mean(0), rna[actual].shape), rna[actual], unit)}
        for name, z in {**representations, "supervised12": svd_scores}.items():
            f = standardized(z, src)
            result[name] = metric(ridge(f[src], rna[tgt], f[query]), rna[actual], unit)
            if name == "predictive_7":
                nested = np.column_stack((f, x))
                result["predictive_7_plus_rna"] = metric(ridge(nested[src], rna[tgt], nested[query]), rna[actual], unit)
        rows[f"0_{last}"] = dict(train=len(src), test=len(query), scores=result,
                                 empirical_regularized_spectrum_tail=float(np.square(spectrum[12:]).sum()))
    return rows


def coordinates(groups, cells, rna):
    train = np.array([r["population"] for r in groups if r["split"] == "train"])
    origin = {d: rna[[r["population"] for r in groups if r["split"] == "train" and r["day"] == d]].mean(0)
              for d in STEPS}
    offsets = rna - np.stack([origin[r["day"]] for r in groups])
    basis = np.linalg.svd(offsets[train], full_matrices=False)[2][:WIDTH].T
    z = offsets @ basis
    covariance = np.stack([np.cov(cloud @ basis, rowvar=False) for cloud in cells])
    sigma = covariance[train].mean(0)
    sigma = 0.9 * sigma + 0.1 * sigma.trace() / WIDTH * np.eye(WIDTH)
    return origin, basis, z, covariance, sigma


def fit_rate(covariance, x, y, horizons):
    axes, basis = np.linalg.eigh(covariance)
    rates = np.r_[0., np.geomspace(0.001, 30, 120)]
    x, y = x @ basis, y @ basis
    fitted = np.exp(-rates[:, None, None] * horizons[None, :, None] / axes[None, None])
    selected = np.mean((fitted * x - y)**2, axis=(1, 2)).argmin()
    return float(rates[selected])


def contract(covariance, rate, duration):
    eigen, vectors = np.linalg.eigh(covariance)
    return (vectors * np.exp(-rate * duration / eigen)) @ vectors.T


def prior_test(groups, rna, origin, basis, z, covariance, sigma):
    train = [(*pair, last - first) for first in STEPS for last in STEPS if last > first
             for pair in ordered_pairs(groups, first, last, "train")]
    a, b, horizon = map(np.asarray, zip(*[(a, b, h) for a, b, _, h in train]))
    rotation = np.linalg.qr(np.random.default_rng(7).normal(size=(WIDTH, WIDTH)))[0]
    priors = {"ou_full": sigma, "ou_diag": np.diag(sigma.diagonal()),
              "ou_isotropic": np.eye(WIDTH) * sigma.trace() / WIDTH,
              "ou_rotated": rotation @ sigma @ rotation.T}
    rates = {name: fit_rate(s, z[a], z[b], horizon) for name, s in priors.items()}
    records = {}
    baseline = np.tile(np.eye(WIDTH), (2, 1, 1))
    for first, last in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3)):
        source, target, units = unpack(ordered_pairs(groups, first, last, "test"))
        src, tgt, _ = unpack(ordered_pairs(groups, first, last, "train"))
        yhat_z = ridge(z[src], z[tgt], z[source])
        full = ridge(standardized(rna, src)[src], rna[tgt], standardized(rna, src)[source])
        mean_predictions = {"stage_mean": np.broadcast_to(origin[last], rna[target].shape),
                            "persist_offset": origin[last] + z[source] @ basis.T,
                            "direct_latent": origin[last] + yhat_z @ basis.T, "direct_rna": full}
        cov_predictions = {"source_covariance": covariance[source], "static_covariance": np.broadcast_to(
            sigma, covariance[source].shape)}
        for name, s in priors.items():
            flow = contract(s, rates[name], last - first)
            mean_predictions[name] = origin[last] + (z[source] @ flow.T) @ basis.T
            cov_predictions[name] = s + flow @ (covariance[source] - s) @ flow.T
        records[f"{first}_{last}"] = {
            "mean": {k: metric(v, rna[target], units) for k, v in mean_predictions.items()},
            "covariance": {k: metric(v, covariance[target], units) for k, v in cov_predictions.items()}}
    check = contract(sigma, rates["ou_full"], 1)
    gap = float(np.max(np.abs(check @ check - contract(sigma, rates["ou_full"], 2))))
    np.testing.assert_allclose(contract(sigma, rates["ou_full"], 0), baseline[0], atol=1e-12)
    assert gap < 1e-12
    return dict(rates=rates, semigroup_max_error=gap, off_diagonal_fraction=float(
        np.linalg.norm(sigma - np.diag(sigma.diagonal())) / np.linalg.norm(sigma)), tasks=records)


def transfer(groups, rna, origin, basis, z, sigma):
    a, b, unit = unpack(ordered_pairs(groups, 2, 3, "test"))
    assert len(a) == 18 and len(set(unit)) == 3
    rec = []
    # The original test groups are reused as separate exploratory environments.
    # For every receiver query, local fit uses its other five backgrounds only.
    for u in sorted(set(unit)):
        hold = np.flatnonzero(unit == u)
        for i in hold:
            local = hold[hold != i]
            xq = z[a[i]][None]
            local_rate = fit_rate(sigma, z[a[local]], z[b[local]], np.ones(len(local)))
            for donor in sorted(set(unit) - {u}):
                other = np.flatnonzero(unit == donor)
                # Match five training backgrounds across both arms.
                other = np.delete(other, int(np.flatnonzero(hold == i)[0]))
                source = z[a[other]]
                _, sv, vt = np.linalg.svd(source, full_matrices=False)
                support = vt[sv > 1e-8 * sv[0]]
                unsupported = np.linalg.norm(xq - (xq @ support.T) @ support) / max(np.linalg.norm(xq), 1e-12)
                exchanged = fit_rate(sigma, source, z[b[other]], np.ones(len(other)))
                scrambled = fit_rate(sigma, source, np.roll(z[b[other]], 1, axis=0), np.ones(len(other)))
                values = {"stage_mean": np.zeros_like(xq), "persist_offset": xq,
                          "local_ou": xq @ contract(sigma, local_rate, 1).T,
                          "exchanged_ou": xq @ contract(sigma, exchanged, 1).T,
                          "scrambled_ou": xq @ contract(sigma, scrambled, 1).T,
                          "donor_direct": ridge(source, z[b[other]], xq)}
                rec.append(dict(receiver=str(u), donor=str(donor), population=int(a[i]), rank=len(support),
                                unsupported=float(unsupported), local_rate=local_rate, exchanged_rate=exchanged,
                                scrambled_rate=scrambled, rmse={name: float(np.sqrt(np.mean(
                                    (origin[3] + val @ basis.T - rna[b[i]])**2))) for name, val in values.items()}))
    summary = {name: float(np.mean([r["rmse"][name] for r in rec])) for name in rec[0]["rmse"]}
    return dict(records=rec, macro=summary, median_unsupported=float(np.median([r["unsupported"] for r in rec])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    groups, cells = DATA.load_archive(args.archive)
    rna = np.stack([c.mean(0) for c in cells])
    if args.round == 1:
        results = latent_readout(groups, cells, rna, args.encoder)
    else:
        origin, basis, z, cov, sigma = coordinates(groups, cells, rna)
        results = (prior_test(groups, rna, origin, basis, z, cov, sigma) if args.round == 2
                   else transfer(groups, rna, origin, basis, z, sigma))
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = dict(round=args.round, numpy=np.__version__, archive_sha256=DATA.digest(args.archive),
                   loader_sha256=DATA.digest(LOADER), code_sha256=DATA.digest(Path(__file__)), results=results)
    (args.out / "result.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"round={args.round} completed", flush=True)


if __name__ == "__main__":
    main()
