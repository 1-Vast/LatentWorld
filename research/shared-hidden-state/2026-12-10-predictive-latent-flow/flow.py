"""Factorial comparison of predictive/reconstruction coordinates and conditional latent flows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


NODES = np.arange(49, 190, 5)
TIMES = NODES[:-1]
DT = 0.5  # physical hours per 5-frame measurement block
EARLY, LATE, RIDGE, RANK = 149, 179, 0.01, 2
GL_NODES = (np.polynomial.legendre.leggauss(3)[0] + 1) / 2
GL_WEIGHTS = np.polynomial.legendre.leggauss(3)[1] / 2


def load(path):
    with np.load(path, allow_pickle=False) as p:
        y = p["y"]
        d = {k: p[k] for k in ("date", "plate", "well", "arm", "dose", "cut", "source_row")}
    if y.ndim != 2 or y.shape[1] != 190 or any(v.shape != (len(y),) for v in d.values()):
        raise ValueError("Expected 190 time frames and one metadata entry per cell")
    if len(np.unique(d["source_row"])) != len(y):
        raise ValueError("Input source rows must be unique, including continuation wells")
    keep = np.isfinite(y[:, NODES[0]-15:NODES[-1]]).all(axis=1)
    y = y[keep]
    d = {k: v[keep] for k, v in d.items()}
    for k in ("date", "plate", "well", "arm"):
        d[k] = d[k].astype(str)
    if not set(d["arm"]).issubset({"natural", "continue", "inhibit"}) or np.any(d["dose"][d["arm"] == "natural"] != 0):
        raise ValueError("Invalid treatment arm or EGF dose for untreated cells")
    d["raw"] = y[:, NODES[0]-15:NODES[0]].astype(float)
    d["x"] = np.stack([y[:, t-15:t].reshape(len(y), 5, 3).mean(axis=2, dtype=float) for t in NODES], axis=1)
    d["obs"] = np.stack([y[:, t-5:t].mean(axis=1, dtype=float) for t in NODES], axis=1)
    return d, int((~keep).sum())


def strata(d, ids):
    arr = np.column_stack([d[k][ids] for k in ("date", "plate", "well")])
    _, winv = np.unique(arr, axis=0, return_inverse=True)
    _, pinv = np.unique(arr[:, :2], axis=0, return_inverse=True)
    _, dinv = np.unique(arr[:, 0], return_inverse=True)
    first_w = np.unique(winv, return_index=True)[1]
    first_p = np.unique(pinv, return_index=True)[1]
    w = 1 / ((dinv.max()+1) * np.bincount(dinv[first_p])[dinv] *
             np.bincount(pinv[first_w])[pinv] * np.bincount(winv)[winv])
    return w, winv


class Moments:
    """Weighted normal equations, accumulated per time edge and quadrature node."""
    def __init__(self, nx, ny):
        self.mass = 0.
        self.sx, self.sy = np.zeros(nx), np.zeros(ny)
        self.xx, self.xy = np.zeros((nx, nx)), np.zeros((nx, ny))

    def add(self, x, y, w):
        self.mass += w.sum()
        self.sx += w @ x
        self.sy += w @ y
        self.xx += x.T @ (w[:, None] * x)
        self.xy += x.T @ (w[:, None] * y)

    def fit(self):
        mean, bias = self.sx / self.mass, self.sy / self.mass
        cov = self.xx / self.mass - np.outer(mean, mean)
        cross = self.xy / self.mass - np.outer(mean, bias)
        scale = np.sqrt(np.maximum(0., np.diag(cov)))
        scale[scale < 1e-8] = 1.
        coef = np.linalg.solve(cov / np.outer(scale, scale) + RIDGE*np.eye(len(mean)), cross / scale[:, None])
        return dict(mean=mean, scale=scale, bias=bias, coef=coef)


def ridge(x, y, w):
    moments = Moments(x.shape[1], y.shape[1])
    moments.add(x, y, w)
    return moments.fit()


def apply(model, x):
    return (x - model["mean"]) / model["scale"] @ model["coef"] + model["bias"]


def encoders(d, tr):
    # The last source boundary is 169, with the fourth non-overlapping future
    # block ending at 189. Every training cell participates at each boundary.
    n = len(NODES) - 4
    x = d["x"][tr, :n].copy()
    obs = d["obs"][tr]
    y = np.stack([obs[:, j:j+n] for j in (1, 2, 4)], axis=-1)
    w, group = strata(d, tr)
    mean = w @ x.mean(axis=1)
    scale = np.sqrt(w @ ((x - mean)**2).mean(axis=1))
    scale[scale < 1e-8] = 1
    x = (x - mean) / scale
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        x[i] -= x[i].mean(axis=0)
        y[i] -= y[i].mean(axis=0)
    flat = x.reshape(-1, 5)
    mass = np.repeat(w / n, n)
    cxx = flat.T @ (mass[:, None] * flat)
    cxy = flat.T @ (mass[:, None] * y.reshape(-1, 3))
    ev, vectors = np.linalg.eigh(cxx)
    L = np.linalg.cholesky(cxx + RIDGE * np.eye(5))
    u, s, _ = np.linalg.svd(np.linalg.solve(L, cxy), full_matrices=False)
    if ev[-RANK] < 1e-12 or s[RANK-1] < 1e-12:
        raise ValueError("Fitted rank is below the preregistered two dimensions")
    mats = {"pca": vectors[:, ::-1][:, :RANK], "rrr": np.linalg.solve(L.T, u[:, :RANK])}
    return {k: dict(axes=v, xmean=mean, xscale=scale) for k, v in mats.items()}, dict(
        residual_xx=cxx, residual_xy=cxy, pca_spectrum=ev[::-1], rrr_spectrum=s)


def encode(enc, x):
    return ((x - enc["xmean"]) / enc["xscale"]) @ enc["axes"]


def field_x(z, dose, active, time, cut):
    dose = np.broadcast_to(dose, (len(z),))
    active = np.broadcast_to(active, (len(z),))
    age = (time - 29) / 160
    return np.column_stack((z, dose, active, dose[:, None]*z, active[:, None]*z,
                            np.full(len(z), age), np.full(len(z), age*age), active * (time-cut) / 40))


def fit_latent(d, tr, enc):
    z = encode(enc, d["x"][tr])
    obs = d["obs"][tr]
    w, _ = strata(d, tr)
    reader = Moments(RANK, 1)
    fdim = 3*RANK + 5
    discrete, fm = Moments(fdim, RANK), Moments(fdim, RANK)
    dose = np.log1p(d["dose"][tr]) / np.log(11)
    inhibits = (d["arm"][tr] == "inhibit").astype(float)
    for j, t in enumerate(NODES):
        reader.add(z[:, j], obs[:, j:j+1], w)
        if j == len(TIMES):
            break
        initial = z[:, j]
        delta = z[:, j+1] - initial
        active = inhibits * (t >= EARLY)
        discrete.add(field_x(initial, dose, active, t+2.5, EARLY), delta, w)
        for u, quadrature in zip(GL_NODES, GL_WEIGHTS):
            x = field_x(initial + u*delta, dose, active, t+5*u, EARLY)
            fm.add(x, delta/DT, w * quadrature)
    return dict(reader=reader.fit(), step=discrete.fit(), fm=fm.fit())


def dx(x, dose):
    return np.column_stack((x, dose, x*dose[:, None]))


def fit_direct(d, tr, name, enc):
    src = d["raw"][tr] if name == "raw" else d["x"][tr, 0]
    if name in enc:
        src = encode(enc[name], src)
    dose = np.log1p(d["dose"][tr]) / np.log(11)
    x = dx(src, dose)
    heads = {}
    for key, mask in (("g0", d["arm"][tr] != "inhibit"), ("g1", d["arm"][tr] == "inhibit")):
        w, _ = strata(d, tr[mask])
        heads[key] = ridge(x[mask], d["obs"][tr[mask], 1:], w)
    return heads


def store(saved, prefix, model):
    saved.update({prefix + "_" + k: v for k, v in model.items()})


def train(d, tr, fold, weights):
    bases, basis_stats = encoders(d, tr)
    store(weights, fold, basis_stats)
    weights[fold + "_train_source_row"] = d["source_row"][tr]
    dynamics, direct = {}, {}
    for key, enc in bases.items():
        store(weights, fold + "_" + key, enc)
        dynamics[key] = fit_latent(d, tr, enc)
        for stage, model in dynamics[key].items():
            store(weights, fold + "_" + key + "_" + stage, model)
    for key in ("raw", "history", "pca", "rrr"):
        direct[key] = fit_direct(d, tr, key, bases)
        for head, model in direct[key].items():
            store(weights, fold + "_direct_" + key + "_" + head, model)
    return bases, dynamics, direct


def maps(model, kind, dose, inhibit, cut, substeps):
    # The learned velocity is affine in z at fixed action and clock. Evaluate the
    # numerical solver at zero and unit coordinates to reuse its exact affine map.
    basis = np.vstack((np.zeros(RANK), np.eye(RANK)))
    result = []
    for t in TIMES:
        active = float(inhibit and t >= cut)
        if kind == "step":
            z = basis + apply(model, field_x(basis, dose, active, t+2.5, cut))
        else:
            z = basis.copy()
            for j in range(substeps):
                time = t + 5*j/substeps
                half = DT / (2*substeps)
                v = apply(model, field_x(z, dose, active, time, cut))
                z = z + 2*half*apply(model, field_x(z + half*v, dose, active, time+2.5/substeps, cut))
        result.append((z[1:] - z[:1], z[0]))
    return result


def roll(z, edge_maps, reader):
    y = []
    for a, b in edge_maps:
        z = z @ a + b
        y.append(apply(reader, z)[:, 0])
    return np.column_stack(y), z


def donors(d, ids):
    pairs = np.column_stack((d["plate"][ids], d["well"][ids]))
    out = np.full(len(ids), -1, dtype=int)
    for tup in np.unique(pairs, axis=0):
        i = np.flatnonzero((pairs == tup).all(axis=1))
        ordered = i[np.argsort(d["source_row"][ids[i]], kind="stable")]
        if len(i) > 1:
            out[ordered] = np.roll(ordered, 1)
    return out


def predict(d, ids, model, dose, cut, natural):
    encs, dynamics, direct = model
    k = (cut - NODES[0]) // 5
    dose = float(np.log1p(dose)/np.log(11))
    active = (d["arm"][ids] == "inhibit")[:, None]
    donor = donors(d, ids)
    out = dict(truth=d["obs"][ids, 1:], initial_observed=d["obs"][ids, 0],
               swap_donor_source_row=np.where(donor >= 0, d["source_row"][ids[donor]], -1))
    for basis, enc in encs.items():
        z0, true_mid = (encode(enc, d["x"][ids, j]) for j in (0, k))
        out[basis + "_observed_mid"] = true_mid
        out[basis + "_start"] = z0
        dyn = dynamics[basis]
        for kind in ("step", "fm"):
            key = basis + "_" + kind
            for n in ((4, 2, 8) if kind == "fm" else (1,)):
                m0 = maps(dyn[kind], kind, dose, False, cut, n)
                m1 = maps(dyn[kind], kind, dose, True, cut, n)
                for (a, b), (x, y) in zip(m0[:k], m1[:k]):
                    np.testing.assert_array_equal(a, x)
                    np.testing.assert_array_equal(b, y)
                prefix, mid = roll(z0, m0[:k], dyn["reader"])
                def suffix(z):
                    cont, _ = roll(z, m0[k:], dyn["reader"])
                    inhib, _ = roll(z, m1[k:], dyn["reader"])
                    return np.column_stack((prefix, cont)), np.column_stack((prefix, inhib))
                cont, inhib = suffix(mid)
                factual = np.where(active, inhib, cont)
                if kind == "fm" and n != 4:
                    out[f"{key}_rk{n}"] = factual
                    continue
                out[key], out[key + "_mid"] = factual, mid
                out[key + "_if_continue"] = cont
                out[key + "_if_inhibit"] = np.full_like(inhib, np.nan) if natural else inhib
                swapped = z0 + (mid[donor] - z0[donor])
                swapped[donor < 0] = np.nan
                for label, state in (("swap", swapped), ("skip", z0), ("restart", true_mid)):
                    c, i = suffix(state)
                    out[key + "_" + label] = np.where(active, i, c)
    for name, heads in direct.items():
        src = d["raw"][ids] if name == "raw" else d["x"][ids, 0]
        if name in encs:
            src = encode(encs[name], src)
        x = dx(src, np.full(len(ids), dose))
        g0, g1 = apply(heads["g0"], x), apply(heads["g1"], x)
        k0, n = (EARLY - NODES[0])//5, len(TIMES) - k
        treated = g0.copy()
        if cut == EARLY:
            treated[:, k:] = g1[:, k:]
        else:
            treated[:, k:] += g1[:, k0:k0+n] - g0[:, k0:k0+n]
        key = "direct_" + name
        out[key] = np.where(active, treated, g0)
        out[key + "_if_continue"] = g0
        out[key + "_if_inhibit"] = np.full_like(treated, np.nan) if natural else treated
    return out


def main(path, outdir):
    d, excluded = load(path)
    primary = ((d["arm"] == "natural") | np.isin(d["dose"], [1., 10.])) & (d["cut"] == EARLY)
    dates = np.unique(d["date"])
    fits, saved, folds = {}, {}, {}
    for j, day in enumerate(dates):
        tr = np.flatnonzero(primary & (d["date"] != day))
        if not len(tr) or not all(np.any(d["arm"][tr] == arm) for arm in ("natural","continue","inhibit")):
            raise ValueError(f"Missing required training arms outside date {day}")
        fold = f"f{j}"
        fits[day] = train(d, tr, fold, saved)
        folds[fold] = dict(held_date=str(day), training_dates=np.unique(d["date"][tr]).tolist(), rows=len(tr))
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / "weights.npz", **saved)
    panels = [("natural", 0., EARLY, d["arm"] == "natural")]
    for dose in sorted(np.unique(d["dose"][d["arm"] != "natural"])):
        for cut, label in ((EARLY, "15h"), (LATE, "18h")):
            mask = (d["dose"] == dose) & ((d["arm"] == "continue") | ((d["arm"] == "inhibit") & (d["cut"] == cut)))
            if np.any(mask & (d["arm"] == "inhibit")):
                panels.append((f"dose{dose:g}_{label}", dose, cut, mask))
    groups = {}
    for label, dose, cut, mask in panels:
        records, indices = {}, []
        for date in dates:
            ids = np.flatnonzero(mask & (d["date"] == date))
            if not len(ids):
                continue
            piece = predict(d, ids, fits[date], dose, cut, label == "natural")
            indices.append(ids)
            for key, value in piece.items():
                records.setdefault(key, []).append(value)
        ids = np.concatenate(indices)
        # Preserve panel row ordering rather than reordering by observation or model score.
        order = np.argsort(ids, kind="stable")
        ids = ids[order]
        pred = {k: np.concatenate(v)[order] for k, v in records.items()}
        meta = {k: d[k][ids] for k in ("source_row", "date", "plate", "well", "arm", "dose")}
        dest = outdir / label
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest / "predictions.npz", **meta, **pred, original_cut=d["cut"][ids],
                            cut=np.full(len(ids), cut))
        groups[label] = dict(cells=len(ids), cut=cut, factual_arms=np.unique(meta["arm"]).tolist(),
                             prediction_keys=sorted(pred), dates=np.unique(meta["date"]).tolist())
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
    manifest = dict(folds=folds, groups=groups, input_sha256=digest.hexdigest(), weight_keys=sorted(saved),
                    incomplete_cells_excluded=excluded, physical_hours_per_edge=DT, frame_boundaries=NODES.tolist(),
                    rank=RANK, ridge=RIDGE, gl_nodes=GL_NODES.tolist(), gl_weights=GL_WEIGHTS.tolist(),
                    rrr_query_offsets=[1,2,4], basis_source_boundaries=NODES[:-4].tolist(),
                    node_history="Five consecutive 3-frame means, oldest first; exclusively before boundary",
                    readout="Mean of five frames immediately before measurement node",
                    field_columns=["z0","z1","logdose","active","logdose*z0","logdose*z1",
                                   "active*z0","active*z1","clock","clock^2","active*(frame-cut)/40"],
                    clock="(frame-29)/160; logdose=log1p(dose)/log(11)",
                    discrete_target="one edge displacement", fm_target="one edge displacement / 0.5 h",
                    direct_features="history, logdose, logdose times each history coordinate",
                    direct_basis="raw=all 15 frames; history=5 three-frame means; pca/rrr=2 coordinates",
                    late_continue="Continuation cells appear in both time-specific panels.")
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.panel, args.out)
