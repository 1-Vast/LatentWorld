"""Check selective RNA forecasts against input libraries and training-only statistics."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


GRID = np.array([0., .03, .1, .3, 1., 3.])
ARMS = np.array([[1., -1., -1., 1.], [1., -1., 1., -1.],
                 [1., 1., -1., -1.], [1., 1., 1., 1.]])
MARKERS = {"ZBTB16": "7704", "FKBP5": "2289"}


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-8, rtol=2e-6, equal_nan=False)


def delta(rows):
    return (rows[3] - rows[2]) - (rows[1] - rows[0])


def mse(truth, pred):
    residual = pred - truth
    b0, b1 = residual[1] - residual[0], residual[3] - residual[2]
    components = ARMS.T @ residual / 4
    parts = np.mean(components ** 2, axis=1)
    endpoint = np.mean(residual ** 2)
    close(parts.sum(), endpoint)
    return dict(zip(("grand_mean", "marginal_history", "marginal_suffix", "interaction",
                     "endpoint", "double_difference", "suffix_after_vehicle", "suffix_after_stim"),
                    map(float, (*parts, endpoint, np.mean((b1-b0)**2),
                                np.mean(b0**2), np.mean(b1**2)))))


def access_probe(train, paired):
    # Stop the real fitting entry point at its first expression access.
    from selective_flow import fit

    class TrainingSliceRead(Exception):
        pass

    class Probe:
        def __getitem__(self, index):
            np.testing.assert_array_equal(index, train)
            raise TrainingSliceRead()

    try:
        fit(Probe(), train.copy(), paired)
    except TrainingSliceRead:
        return
    raise AssertionError("Actual fitting entry did not request the training expression slice")


def training_terms(x, paired, archive, check_prior):
    # x has independent axes [arm, retained library within arm, selected gene].
    m = x.mean(axis=1)
    g, h, a, j = ARMS.T @ m / 4.
    raw = np.stack([h, a, j])
    n = x.shape[1]
    if paired:
        effects = np.einsum("ac,ang->ncg", ARMS[:, 1:] / 4., x)
        noise = ((effects - effects.mean(0))**2).sum(0)/(n*(n-1))
        df = n-1
    else:
        pool = ((x-m[:, None])**2).sum(axis=(0, 1))/(16*n*(n-1))
        noise = np.tile(pool, (3, 1))
        df = 4*(n-1)
    mod = noise[2].copy()
    for idx in np.array_split(np.argsort(g, kind="stable"), 10):
        mod[idx] = (noise[2, idx]*df + 8*noise[2, idx].mean())/(df+8)
    rate = np.clip(1-noise.sum(1)/np.maximum((raw**2).sum(1), 1e-20), 0, 1)
    for key, val in (("raw_coef", raw), ("rates", rate), ("noise", noise[2]),
                     ("moderated", mod), ("g", g)):
        close(archive[key], val)
    var = np.maximum(mod[:, None], 1e-9) + GRID**2
    logdensity = -0.5*(np.log(var) + j[:, None]**2/var)
    density = np.exp(logdensity-logdensity.max(axis=1, keepdims=True))

    def responsibilities(weights):
        mass = density*np.maximum(weights, 1e-15)
        return mass/mass.sum(1, keepdims=True)

    pi = archive["pi"]
    assert pi.shape == GRID.shape and np.all(pi >= 0)
    close(pi.sum(), 1.)
    if check_prior:
        running = np.full(len(GRID), 1./len(GRID))
        for _ in range(120):
            updated = responsibilities(running).mean(0)
            stopped = np.max(np.abs(updated-running)) < 1e-6
            running = updated
            if stopped:
                break
        close(running, pi)
    local_j = j*np.sum(responsibilities(pi)*GRID**2/var, axis=1)
    base = raw*rate[:, None]
    return g, {"zero": np.vstack([base[:2], np.zeros_like(j)]),
               "global": base, "local": np.vstack([base[:2], local_j])}


def projections(archive, g, coef):
    forecasts = {}
    for name, c in coef.items():
        close(archive["coef_"+name], c)
        direct = g + ARMS[:, 1:] @ c
        forecasts["direct_"+name] = direct
        d = archive["D_"+name]
        assert d.shape == (len(g), 2)
        close(d.T @ d, np.eye(2))
        weighted = c * np.array([[1.], [1.], [2.]])
        energy = max(1e-15, np.sum(weighted**2))
        lost = np.sum((weighted - weighted@d@d.T)**2)/energy
        close(lost, np.maximum(0, np.linalg.eigvalsh(weighted@weighted.T)[0])/energy)
        state = c@d
        cut = np.vstack([-state[0], state[0]])
        close(archive["cut_"+name], np.column_stack(([-1., 1.], cut)))
        rollout = []
        for k, history in enumerate((-1, 1)):
            for action in (-1, 1):
                v = action*(state[1]+history*state[2])
                zmid = cut[k] + .5*v
                rollout.append(g + (zmid + .5*v)@d.T)
        forecasts["flow_"+name] = np.stack(rollout)
        close(forecasts["flow_"+name], g + ((direct-g)@d)@d.T)
    for key, pred in forecasts.items():
        close(pred, archive[key])
    return forecasts


def panel_data(path):
    with np.load(path, allow_pickle=False) as panel:
        y, gene, unit = panel["expression"].astype(float), panel["gene"].astype(str), panel["unit"].astype(str)
        h, a = panel["history"], panel["suffix"]
        assert np.isin(h, [0, 1]).all() and np.isin(a, [0, 1]).all()
        assert y.shape == (len(h), len(gene)) and len(np.unique(gene)) == len(gene)
        counted = "counts" in panel
        if counted:
            counts = panel["counts"].astype(float)
            assert counts.shape == y.shape and np.isfinite(counts).all() and np.all(counts >= 0)
            close(y, np.log1p(1e6*counts/counts.sum(axis=1, keepdims=True)))
        if "fpkm" in panel:
            fpkm = panel["fpkm"].astype(float)
            visible = np.isfinite(fpkm)
            np.testing.assert_array_equal(visible, np.isfinite(y))
            close(y[visible], np.log1p(fpkm[visible]))
        a549 = "accession" in panel and "ERR5000295" in panel["accession"].astype(str)
        if a549:
            expected = {f"ERR{5000295+i}": ((3, 2, 1, 0)[i//3], str(i%3+1)) for i in range(12)}
            assert dict(zip(panel["accession"].astype(str), zip(2*h+a, unit))) == expected
            assert len(unit) == 12 and counted
            for symbol, gid in MARKERS.items():
                np.testing.assert_array_equal(panel["gene_id"][gene == symbol].astype(str), [gid])
    return y, gene, unit, (2*h+a).astype(int), counted, a549


def audit(panel, run):
    y, gene, unit, arm, counted, a549 = panel_data(panel)
    summary = json.loads((run/"summary.json").read_text(encoding="utf8"))
    paired = summary["paired"]
    arms = [np.flatnonzero(arm == k) for k in range(4)]
    if paired:
        units = np.unique(unit)
        splits = [tuple(rows[unit[rows] == u].item() for rows in arms) for u in units]
    else:
        assert all(len(rows) == 3 for rows in arms)
        splits = list(itertools.product(*arms))
        assert len(splits) == len(set(splits)) == 81
    assert len(splits) == summary["splits"]
    assert {p.name for p in run.glob("split_*.npz")} == {f"split_{j}.npz" for j in range(len(splits))}
    close(summary["scale_grid"], GRID)
    total, marker_errors, truths, sizes, weights, replayed_prior = {}, {}, {}, [], [], []
    same_number_truth, same_number_residual = {}, {}
    for j, picks in enumerate(splits):
        test = np.array(picks)
        train = np.array([sorted(rows[rows != held], key=lambda i: unit[i]) for rows, held in zip(arms, test)])
        assert not np.intersect1d(train, test).size
        np.testing.assert_array_equal(np.sort(np.r_[train.ravel(), test]), np.arange(len(unit)))
        prior_check = paired or j % 8 == 0 or j == len(splits)-1
        with np.load(run/f"split_{j}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["train"], train)
            np.testing.assert_array_equal(z["test"], test)
            x = y[train]
            selected = np.flatnonzero(np.isfinite(x).all(axis=(0, 1)) &
                                      (x.mean(1).max(0) > np.log(2.)))
            np.testing.assert_array_equal(z["score"], selected)
            truth = y[test][:, selected]
            assert np.isfinite(truth).all()
            close(z["truth"], truth)
            sizes.append(len(selected))
            weights.append(z["pi"])
            if prior_check:
                access_probe(train, paired)
                replayed_prior.append(j)
            g, c = training_terms(x[:, :, selected], paired, z, prior_check)
            predictions = projections(z, g, c)
        for key, pred in predictions.items():
            for metric, val in mse(truth, pred).items():
                total.setdefault((key, metric), []).append(val)
                if paired:
                    close(summary["by_paired_unit_mse"][unit[test[0]]][key][metric], val)
        for symbol in MARKERS:
            idx = np.flatnonzero(gene == symbol)
            if not len(idx):
                continue
            # Compute truth before checking the training-defined expression mask.
            raw_delta = float(delta(y[test, idx.item()]))
            measured = truths.setdefault(symbol, [])
            measured.append(raw_delta)
            same_number = len(set(unit[test])) == 1
            if same_number:
                same_number_truth.setdefault(symbol, {})[unit[test[0]]] = raw_delta
            position = np.flatnonzero(selected == idx[0])
            if len(position):
                for key, pred in predictions.items():
                    error = delta(pred[:, position.item()]) - raw_delta
                    marker_errors.setdefault((symbol, key), []).append(float(error**2))
                    if same_number:
                        same_number_residual.setdefault((symbol, key), []).append(float(error**2))
    if not paired:
        assert not summary["by_paired_unit_mse"]
    macros = summary["macro_rmse"]
    assert {(key, k) for key, m in macros.items() for k in m} == set(total)
    for (key, metric), values in total.items():
        close(macros[key][metric], np.sqrt(np.mean(values)))
    close(summary["mean_fitted_prior_weights"], np.mean(weights, axis=0))
    np.testing.assert_array_equal(summary["n_features_range"], [min(sizes), max(sizes)])
    reported = summary["marker_double_rmse"]
    assert {(g, key) for g, methods in reported.items() for key in methods} == set(marker_errors)
    for (g, key), errors in marker_errors.items():
        assert reported[g][key]["n"] == len(errors)
        close(reported[g][key]["double_rmse"], np.sqrt(np.mean(errors)))
    markers = {}
    for symbol, vals in truths.items():
        idx = np.flatnonzero(gene == symbol).item()
        means = [float(y[rows, idx].mean()) for rows in arms]
        close(np.mean(vals), delta(np.array(means)))
        markers[symbol] = dict(arm_means_00_01_10_11=means, mean_double=float(np.mean(vals)),
            positive=int(np.sum(np.asarray(vals) > 0)), negative=int(np.sum(np.asarray(vals) < 0)),
            range_double=[min(vals), max(vals)], observed_splits=len(vals),
            scored_splits=len(marker_errors.get((symbol, "direct_local"), ())),
            same_number_truth=same_number_truth.get(symbol, {}),
            same_number_rmse={k: float(np.sqrt(np.mean(v))) for (s, k), v in same_number_residual.items() if s == symbol},
            all_scored_rmse={k: float(np.sqrt(np.mean(v))) for (s, k), v in marker_errors.items() if s == symbol})
    if a549:
        assert set(markers) == set(MARKERS)
    return dict(verified=True, panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(),
        paired=paired, splits=len(splits), gene_range=[min(sizes), max(sizes)],
        checked_counts_scale=counted, a549_identity_verified=a549, marker_truth=markers,
        prior_recomputed_and_fit_entry_probed_splits=replayed_prior,
        methods=sorted(macros), metrics_per_method=len(next(iter(macros.values()))),
        scope="All saved training slices, scored genes, RNA outcomes, local/global posterior predictions, weighted rank-two optima, common cuts and reported scores checked. The designated training expression read was probed at entry on the listed splits. Repeated Cartesian choices reuse libraries.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "run", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    args = p.parse_args()
    result = audit(args.panel, args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
