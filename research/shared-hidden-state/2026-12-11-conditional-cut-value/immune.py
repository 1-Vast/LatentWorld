"""Leave whole donors and physical clocks out of RNA branch prediction."""

import csv
from hashlib import sha256
import gzip
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import minimize_scalar


HOURS = np.array([0, 6, 12, 24, 48, 72])
DONORS = ("D1", "D2", "D3", "D4")
SHA256 = "4253af039a19f6652000c7acc78b5e412441ebde6144830519d950106c99d5cd"


def read(source):
    assert sha256(source.read_bytes()).hexdigest() == SHA256
    with gzip.open(source, "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        keys = {}
        for i, name in enumerate(header[1:]):
            kind, hour, donor = re.fullmatch(r"RIB\d+_Pan_T_cells_(?:(ctr|act)_)?(\d+)h_(D[1-4])", name).groups()
            idx, tick = DONORS.index(donor), int(np.flatnonzero(HOURS == int(hour))[0])
            for action in ((0, 1) if kind is None else (int(kind == "act"),)):
                assert (idx, action, tick) not in keys
                keys[idx, action, tick] = i
        records = [row for row in reader if row[0].startswith("ENSG")]
    genes = np.array([r[0] for r in records])
    counts = np.asarray([r[1:] for r in records], dtype=float)
    assert counts.shape[1] == 44 and len(set(keys.values())) == 44 and len(keys) == 48
    mean = np.log1p(1e6*counts/counts.sum(axis=0))
    y = np.empty((4, 2, 6, len(genes)))
    for key, column in keys.items():
        y[key] = mean[:, column]
    return y, genes


def interpolate(curve, known, tick):
    if tick in known:
        return curve[tick]
    hour = HOURS[tick]
    position = np.searchsorted(HOURS[known], hour)
    if position == len(known):
        return curve[known[-1]]
    left, right = known[position-1:position+1]
    frac = (hour-HOURS[left])/(HOURS[right]-HOURS[left])
    return (1-frac)*curve[left] + frac*curve[right]


def fit_rates(latent, active, actions):
    starts, ends = active[:-1], active[1:]
    elapsed = (HOURS[ends]-HOURS[starts])[None, None, :]
    x = latent[:, actions][:, :, starts]
    y = latent[:, actions][:, :, ends]
    rates = []
    for j in range(latent.shape[-1]):
        coeff = max(float(np.mean(x[..., j]**2 + y[..., j]**2)), 1e-10)

        def loss(rate):
            residual = y[..., j] - x[..., j]*np.exp(-rate*elapsed)
            return np.mean(residual**2)/coeff + 0.02*(rate*24)**2

        fit = minimize_scalar(loss, bounds=(0., 1/6), method="bounded", options={"xatol": 1e-10})
        assert fit.success
        rates.append(fit.x)
    return np.asarray(rates)


def query_basis(residual, active):
    n = residual.shape[-1]
    starts, ends = active[:-1], active[1:]
    x = residual[:, :, starts].reshape(-1, n)
    y = residual[:, :, ends].reshape(-1, n)
    origin = np.repeat(residual[:, 0, :1], len(ends), axis=1).reshape(-1, n)
    contrast = (residual[:, 1, ends]-residual[:, 0, ends]).reshape(-1, n)

    def unit(block):
        return block / np.sqrt(np.sum(block*block))

    x = np.vstack((unit(x), unit(origin)))
    y = np.vstack((unit(y), unit(contrast)))
    q, r = np.linalg.qr(x.T, mode="reduced")
    _, dy = np.linalg.qr(y.T, mode="reduced")
    left, _, _ = np.linalg.svd(r@dy.T, full_matrices=False)
    return (q@left[:, :4]).T


def ridge_predict(x, y, test):
    rms = np.mean(np.sum(x*x, axis=-1))
    gram = x@x.T + 0.5*max(rms, 1e-9)*np.eye(len(x))
    weight = np.linalg.solve(gram, y)
    return test@x.T@weight, weight


def score(rows, start):
    truth = np.stack([r["truth"] for r in rows])
    diff = truth[:, 1]-truth[:, 0]
    ref = np.stack([r["reference"] for r in rows])
    null_mse = np.mean((ref[:, 1]-ref[:, 0]-diff)**2)
    report = {}
    for model in rows[0]["predictions"]:
        p = np.stack([r["predictions"][model] for r in rows])
        err = (p[:, 1]-p[:, 0]-diff)**2
        report[model] = dict(branch=float(np.sqrt(err.mean())), endpoint=float(np.sqrt(np.mean((p-truth)**2))),
                             improvement_mse=float(null_mse-err.mean()))
        if start == 1:
            # Absolute error is separately reported from the RNA change anchored to the known 6 h measurement.
            own = np.stack([r["predicted_origin"][model] for r in rows])
            true_anchor = np.stack([r["observed_origin"] for r in rows])
            report[model]["post_cut_change"] = float(np.sqrt(np.mean((p-own-truth+true_anchor)**2)))
    for key in rows[0]["branch_projection_floor_mse"]:
        report[key]["projection_floor"] = float(np.sqrt(np.mean(
            [r["branch_projection_floor_mse"][key] for r in rows])))
    return report


def fold(data, genes, held, hide):
    active = np.array([k for k in range(len(HOURS)) if k != hide])
    train = np.array([k for k in range(4) if k not in held])
    tr = data[train][:, :, active]
    selected = np.argsort(-tr.mean(axis=(0, 1, 2)), kind="stable")[:2048]
    values = data[..., selected]
    curve = values[train].mean(0)
    curve[:, np.setdiff1d(np.arange(6), active)] = np.nan
    residual = values-curve
    matrix = residual[train][:, :, active].reshape(-1, len(selected))
    _, _, right = np.linalg.svd(matrix, full_matrices=False)
    basis = right[:4]
    future_basis = query_basis(residual[train], active)
    z = residual@basis.T
    z_future = residual@future_basis.T
    same = fit_rates(z[train], active, (0, 1))
    separate = np.stack([fit_rates(z[train], active, (a,)) for a in (0, 1)])
    future_rate = np.stack([fit_rates(z_future[train], active, (a,)) for a in (0, 1)])
    for rate in (*separate, same, *future_rate):
        np.testing.assert_allclose(np.exp(-3*rate)*np.exp(-9*rate), np.exp(-12*rate),
                                   atol=1e-13, rtol=0)
    rows = []
    theta = dict(genes=genes[selected], basis=basis, curve=curve[:, active], active=active,
                 fixed_rate=same, conditional_rates=separate, future_basis=future_basis, future_rates=future_rate)
    for start in (0, 1):
        origin = z[list(held), :, start].copy()
        future_origin = z_future[list(held), :, start].copy()
        if start == 0:
            np.testing.assert_allclose(origin[:, 0], origin[:, 1], atol=1e-12, rtol=0)
        for tick in range(start+1, len(HOURS)):
            ref = np.stack([interpolate(curve[a], active, tick) for a in (0, 1)])
            cross = {}
            horizons = HOURS[tick]-HOURS[start]
            values0 = curve[:, start]
            def advance(hidden, rate, space):
                phase = np.exp(-horizons*rate)
                return ref + (hidden*phase)@space

            pred = {"template": np.broadcast_to(ref, (len(held), *ref.shape)).copy(),
                    "carry_residual": advance(origin, 0., basis),
                    "shared_rate": advance(origin, same, basis),
                    "action_rate": advance(origin, separate, basis),
                    "query_flow": advance(future_origin, future_rate, future_basis)}
            predicted_origin = {"template": np.broadcast_to(values0, (len(held), *values0.shape)).copy()}
            for name in ("carry_residual", "shared_rate", "action_rate"):
                predicted_origin[name] = values0 + origin@basis
            predicted_origin["query_flow"] = values0 + future_origin@future_basis
            if len(held) == 2:
                pred["action_rate_swapped"] = advance(origin[::-1], separate, basis)
                predicted_origin["action_rate_swapped"] = values0 + origin[::-1]@basis
                pred["query_flow_swapped"] = advance(future_origin[::-1], future_rate, future_basis)
                predicted_origin["query_flow_swapped"] = values0 + future_origin[::-1]@future_basis
            for label, reps in (("direct_four", z), ("direct_full", residual), ("query_direct", z_future)):
                fit = []
                predicted_origin[label] = values[list(held), :, start]
                for action in (0, 1):
                    x = reps[:, action, start]
                    forecasts = {}
                    weights = {}
                    for future in active[active > start]:
                        forecast, weights[int(future)] = ridge_predict(x[train], residual[train, action, future], x[list(held)])
                        forecasts[int(future)] = forecast
                    future_ticks = np.array(sorted(forecasts))
                    fit.append(interpolate(forecasts, future_ticks, tick))
                    cross[f"{label}_{action}"] = weights
                pred[label] = ref + np.stack(fit, axis=1)
            for j, donor in enumerate(held):
                remaining = values[donor, :, tick]-ref
                contrast = remaining[1]-remaining[0]
                floors = {name: np.mean((contrast-(contrast@space.T)@space)**2)
                          for name, space in (("action_rate", basis), ("query_flow", future_basis))}
                rows.append(dict(donor=DONORS[donor], start=int(start), tick=tick,
                                 truth=values[donor, :, tick], reference=ref, observed_origin=values[donor, :, start],
                                 encoded_origin=origin[j], encoded_future_origin=future_origin[j],
                                 branch_projection_floor_mse=floors, predictions={k:v[j] for k,v in pred.items()},
                                 predicted_origin={k:v[j] for k,v in predicted_origin.items()}, direct_weights=cross))
    return dict(held=[DONORS[i] for i in held], parameters=theta, rows=rows)


def save_folds(folds, out):
    for protocol, runs in folds.items():
        for i, run in enumerate(runs):
            rows = run["rows"]
            arrays = dict(run["parameters"])
            arrays["held"] = np.asarray(run["held"])
            for key in ("donor", "start", "tick", "truth", "reference", "observed_origin",
                        "encoded_origin", "encoded_future_origin"):
                arrays[key] = np.stack([r[key] for r in rows])
            for key in ("predictions", "predicted_origin", "branch_projection_floor_mse"):
                for name in rows[0][key]:
                    arrays[f"{key}_{name}"] = np.stack([r[key][name] for r in rows])
            for start in (0, 1):
                first = next(r for r in rows if r["start"] == start)
                for name, weights in first["direct_weights"].items():
                    for clock, weight in weights.items():
                        arrays[f"weight_{start}_{name}_{clock}"] = weight
            np.savez_compressed(out/f"{protocol}_{i}.npz", **arrays)


def main(source, out):
    values, genes = read(source)
    all_scores = {}
    all_folds = {}
    for protocol, hide in (("observed", -1), ("clock24", 3), ("clock72", 5)):
        folds = [fold(values, genes, (i,), hide) for i in range(4)]
        if hide < 0:
            all_folds["pair_observed"] = [fold(values, genes, pair, hide) for pair in combinations(range(4), 2)]
        all_folds[protocol] = folds
    for protocol, folds in all_folds.items():
        rows = [r for f in folds for r in f["rows"]]
        out_scores = {}
        for start in (0, 1):
            for tick in range(start+1, len(HOURS)):
                panel = [r for r in rows if (r["start"], r["tick"]) == (start, tick)]
                values_donor = {d: score([r for r in panel if r["donor"] == d], start) for d in DONORS}
                out_scores[f"{HOURS[start]}->{HOURS[tick]}"] = dict(all=score(panel, start), by_donor=values_donor)
        all_scores[protocol] = out_scores
    out.mkdir(parents=True, exist_ok=True)
    (out/"scores.json").write_text(json.dumps(all_scores, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    save_folds(all_folds, out)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
