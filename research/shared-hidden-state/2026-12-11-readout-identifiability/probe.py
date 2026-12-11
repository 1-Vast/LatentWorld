"""Readout comparison at a frozen RNA encoder and a saved Gaussian state."""

import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from jerber import advance, empirical, moments, quantiles
from snapshot_ot import setup


ALPHAS = (.0001, .001, .01, .1, 1., 10.)
METHOD = "diffusive_moments_rollout"
UPPER = np.triu_indices(3)


def pack(m, cov):
    return np.column_stack([m, cov[:, UPPER[0], UPPER[1]]])


def group_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / (len(counts) * counts[inverse])


def ridge_curve(x, y, w, normalize):
    ix, iy = w @ x, w @ y
    width = np.sqrt(w @ (x-ix)**2) if normalize else np.ones(x.shape[1])
    width = np.where(width > 1e-12, width, 1.)
    z = (x - ix) / width
    u, s, v = np.linalg.svd(z * np.sqrt(w[:, None]), full_matrices=False)
    r = u.T @ ((y - iy) * np.sqrt(w[:, None]))
    coefs = np.array([(v.T @ ((s / (s*s+a))[:, None] * r)) / width[:, None] for a in ALPHAS])
    return coefs, iy[None, :] - ix @ coefs


def readout(x, y, groups, train, normalize):
    validation = np.zeros(len(ALPHAS))
    for g in np.unique(groups[train]):
        inside = train & (groups != g)
        valid = train & (groups == g)
        coef, intercept = ridge_curve(x[inside], y[inside], group_weights(groups[inside]), normalize)
        preds = x[valid] @ coef + intercept[:, None, :]
        validation += np.mean((preds - y[valid])**2, axis=(1, 2))
    selected = int(np.argmin(validation))
    coef, intercept = ridge_curve(x[train], y[train], group_weights(groups[train]), normalize)
    return x @ coef[selected] + intercept[selected], coef[selected], intercept[selected], ALPHAS[selected]


def pergroup(delta, groups):
    return {str(g): float(np.mean(delta[groups == g]**2)) for g in np.unique(groups)}


def run_study(name, source, archive, out):
    cells, split, group, time = source
    tr, te = split == "train", split == "test"
    assert not set(group[tr]) & set(group[te])
    np.testing.assert_array_equal(time[:, 0], np.full(len(cells), time[0, 0]))
    fit_cells = cells[tr].reshape(-1, cells.shape[-1]).astype(float)
    center = fit_cells.mean(0)
    _, singular, axis = np.linalg.svd(fit_cells-center, full_matrices=False)
    x = (cells-center) @ (axis[:3].T / (singular[:3] / np.sqrt(len(fit_cells))))
    m, v = moments(x)
    ini = pack(m[:, 0], v[:, 0])
    with np.load(archive, allow_pickle=False) as old:
        theta = old[METHOD+"_parameters"]
        params = theta[:3], theta[3:6], theta[6]
        cut = advance((m[:, 0], v[:, 0]), time[:, 0], *params)
        end = advance(cut, time[:, 1], *params)
        for state, stage in ((cut, "cut"), (end, "final")):
            for value, typ in zip(state, ("mean", "cov")):
                np.testing.assert_allclose(value[te], old[f"{METHOD}_{stage}_{typ}"], atol=1e-10, rtol=1e-10)
    cut_x = pack(*cut)
    point_scale = np.exp(params[0] * time[0, 0])
    zero_m, zero_v = np.zeros((1, 3)), np.zeros((1, 3, 3))
    offset = pack(*advance((zero_m, zero_v), time[0, 0], *params))[0]
    diag = np.r_[point_scale, np.outer(point_scale, point_scale)[UPPER]]
    np.testing.assert_allclose(ini * diag + offset, cut_x, atol=1e-12, rtol=0.)
    reversed_x = (cut_x-offset)/diag
    recovery = float(abs(reversed_x - ini).max())
    assert recovery < 1e-10

    raw_features = np.column_stack([cells[:, 0].mean(1), cells[:, 0].var(1, ddof=1)])
    features = {
        "start": (ini, True),
        "saved_raw": (cut_x, False),
        "saved_scaled": (cut_x, True),
        "saved_inverse": (reversed_x, True),
        "wider_start": (np.column_stack([ini, raw_features]), True),
        "only_marginal_start": (ini[:, np.r_[0:3, 3, 6, 8]], True),
    }
    native_q = [quantiles(s).reshape(len(cells), -1) for s in (cut, end)]
    actual_end = empirical(x[:, 2]).reshape(len(cells), -1)
    saved = dict(cut=cut_x[te], end=np.stack(native_q)[1, te], group=group[te], diag=diag, offset=offset,
                 start=ini[te], eigenvectors=axis[:3], center=center, theta=theta)
    results = {}
    max_reader_diff = 0.
    for h in (0, 1):
        a = x[:, 1, h::2]
        b = x[:, 1, 1-h::2]
        actual_cut = empirical(b).reshape(len(cells), -1)
        observed_stats = pack(*moments(a))
        extra = {
            "observed_cut": (observed_stats, True),
            "start_and_observed_cut": (np.column_stack((ini, observed_stats)), True),
        }
        for name_task, label, physical in (
            ("change", actual_end-actual_cut, native_q[1]-native_q[0]),
            ("endpoint", actual_end, native_q[1]),
        ):
            key = f"half{h}_{name_task}"
            saved[key+"_target"] = label[te]
            w = group_weights(group[tr])
            native_bias = w @ (label[tr]-physical[tr])
            fitted = {"native": physical, "template": np.broadcast_to(w @ label[tr], label.shape),
                      "native_bias_calibrated": physical+native_bias}
            hyper = {}
            for method, (design, norm) in (features | extra).items():
                pp, coef, intercept, alpha = readout(design, label, group, tr, norm)
                fitted[method] = pp
                hyper[method] = alpha
                saved[key+"_"+method+"_coef"] = coef
                saved[key+"_"+method+"_intercept"] = intercept
            cal, coef, intercept, alpha = readout(cut_x, label-physical, group, tr, True)
            fitted["native_residual"] = physical + cal
            hyper["native_residual"] = alpha
            saved[key+"_native_residual_coef"] = coef
            saved[key+"_native_residual_intercept"] = intercept
            for compare in ("saved_scaled", "saved_inverse"):
                diff = abs(fitted["start"]-fitted[compare]).max()
                assert diff < 1e-8, (name, key, compare, diff)
                max_reader_diff = max(max_reader_diff, float(diff))
            results[key] = {"scores": {m: pergroup(y[te]-label[te], group[te]) for m, y in fitted.items()},
                            "penalties": hyper}
            saved.update({key+"_"+m: y[te] for m, y in fitted.items()})
    np.savez_compressed(out / (name.lower() + "_readouts.npz"), **saved)
    totals = {}
    for task in ("change", "endpoint"):
        a, b = [results[f"half{i}_{task}"]["scores"] for i in (0, 1)]
        totals[task] = {method: {"rmse": float(np.sqrt(np.mean([*a[method].values(), *b[method].values()]))),
                                 "by_group": {g: float(np.sqrt((v+b[method][g])/2.)) for g, v in a[method].items()}}
                        for method in a}
    return {"train_n": int(tr.sum()), "held_n": int(te.sum()),
            "group_count": len(np.unique(group[te])), "scale_min_max": [float(diag.min()), float(diag.max())],
            "condition_number": float(diag.max()/diag.min()), "recover_z0_max_error": recovery,
            "positive_coordinate_readout_equality": max_reader_diff, "retained_model": METHOD,
            "outcomes": totals, "fold_scores": results}


def main(jerber, cuomo, reference, prior, out):
    out.mkdir(parents=True, exist_ok=True)
    data = setup(jerber, cuomo, json.loads(reference.read_text(encoding="utf-8")))
    info = {}
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (jerber, cuomo, reference)}
    for study, panel in data.items():
        archive = prior / (study.lower() + "_states.npz")
        hashes[archive.name] = sha256(archive.read_bytes()).hexdigest()
        info[study] = run_study(study, panel, archive, out)
    (out/"summary.json").write_text(json.dumps({"sources": hashes, "studies": info}, indent=2,
                                               allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(v) for v in sys.argv[1:]))
