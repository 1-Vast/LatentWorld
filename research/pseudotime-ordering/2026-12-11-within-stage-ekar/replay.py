"""Rebuild EKAR ranks, fit coefficients by augmented least squares, and score with signed cell weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def panel(path):
    with np.load(path, allow_pickle=False) as f:
        return {"y": f["y"], "proteins": f["proteins"], "row": f["source_row"],
                "day": f["plate"].astype(int), "well": f["well"].astype(int), "arm": f["arm"] == "inhibit"}


def blocks(y, end):
    return np.stack([np.mean(y[:, stop - 4:stop + 1], axis=1) for stop in (end - 10, end - 5, end)], axis=1)


def ranks(raw, ref):
    projection = ((raw - ref["mean"]) / ref["scale"]) @ ref["axes"]
    distance, ids = cKDTree(ref["train_projection"]).query(projection, k=12)
    weights = np.exp(-np.square(distance / (distance[:, -1:] + 1e-12)))
    result = []
    for key in ("root_dist", "geometry_dist"):
        field = ref[key]
        value = np.sum(field[ids] * (weights / weights.sum(axis=1, keepdims=True)), axis=1)
        result.append((np.searchsorted(np.sort(field), value, side="right") + .5) / (len(field) + 1))
    return np.stack(result, axis=1)


def extract(d, dates, end, kind, ref):
    raw = blocks(d["y"], end)
    target = d["proteins"] if kind == "proteins" else np.stack([
        d["y"][:, end + h - 4:end + h + 1].mean(axis=1) for h in (10, 20, 40)], axis=1)
    keep = dates & np.isfinite(raw).all(1) & np.isfinite(target).all(1)
    out = {k: d[k][keep] for k in ("day", "well", "arm", "row")}
    out.update(raw=raw[keep], ranks=ranks(raw[keep], ref), target=target[keep])
    return out


def df_features(x, r, model):
    terms = []
    if model.startswith("direct"):
        terms += [x[:, i] for i in range(x.shape[1])]
        terms += [x[:, i] * x[:, j] for i, j in zip(*np.triu_indices(x.shape[1]))]
    for name, j in (("neutral", 1), ("root", 0)):
        if name in model:
            terms += [r[:, j], np.square(r[:, j])]
    return np.stack(terms, axis=1)


def equal_wells(day, well):
    w = np.zeros(len(day))
    for d in np.unique(day):
        rows = np.flatnonzero(day == d)
        _, index, counts = np.unique(well[rows], return_inverse=True, return_counts=True)
        w[rows] = 1 / (len(np.unique(day)) * len(counts) * counts[index])
    return w


def signed_weights(d, group):
    """One harvest day. Factual and common-population contrasts have different signed cell weights."""
    fact, common, loss = (np.zeros(len(group)) for _ in range(3))
    for arm in (0, 1):
        arm_rows = np.flatnonzero(d["arm"] == arm)
        wells = [arm_rows[d["well"][arm_rows] == w] for w in np.unique(d["well"][arm_rows])]
        wells = [ids for ids in wells if min(np.count_nonzero(group[ids]), np.count_nonzero(~group[ids])) >= 8]
        assert wells
        for ids in wells:
            for high in (False, True):
                subset = ids[group[ids] == high]
                sign = 1 if high else -1
                common[subset] = sign * .5 / (len(wells) * len(subset))
                fact[subset] = common[subset] * (2 if arm else -2)
            loss[ids] = .5 / (len(wells) * len(ids))
    return fact, common, loss


def verify(paneldir, result):
    expected = json.loads((result / "scores.json").read_text())
    panels = {}
    for dose in ("10", "1"):
        path = paneldir / f"dose{dose}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["source_sha256"][dose]
        panels[dose] = panel(path)
    errors, counts = {}, {}

    def check(name, actual, wanted):
        actual, wanted = np.asarray(actual), np.asarray(wanted)
        assert actual.shape == wanted.shape, (name, actual.shape, wanted.shape)
        error = float(np.max(np.abs(actual - wanted)))
        if not np.isfinite(error) or error > 2e-9:
            raise AssertionError(f"{name} differs by {error}")
        errors[name] = max(error, errors.get(name, 0.0))
        counts[name] = counts.get(name, 0) + 1

    files = 0
    for day in (1, 2, 3):
        for cut in (108, 148):
            key = f"day{day}_frame{cut}"
            folder = result / key
            with np.load(folder / "teacher.npz", allow_pickle=False) as archive:
                ref = dict(archive)
            train = panels["10"]
            assert np.isin(ref["source_row"], train["row"][train["day"] != day]).all()
            assert ref["frame"].max() == cut and ref["frame"].min() == 48
            for kind in (["reporter", "proteins"] if cut == 148 else ["reporter"]):
                tr = extract(train, train["day"] != day, cut, kind, ref)
                for dose in ("10", "1"):
                    d = panels[dose]
                    te = extract(d, d["day"] == day, cut, kind, ref)
                    rows = np.arange(len(te["arm"]))
                    exp = expected["folds"][key]["tests"][dose][kind]["models"]
                    with np.load(folder / f"dose{dose}_{kind}.npz", allow_pickle=False) as a:
                        files += 1
                        np.testing.assert_array_equal(tr["row"], a["train_row"])
                        for attr in ("row", "day", "well", "arm"):
                            np.testing.assert_array_equal(te[attr], a[attr])
                        assert not np.intersect1d(te["row"], tr["row"]).size
                        check("held_ranks", te["ranks"], a["ranks"])
                        x = (te["raw"] - a["raw_center"]) / a["raw_scale"]
                        xt = (tr["raw"] - a["raw_center"]) / a["raw_scale"]
                        check("held_history", x, a["x"])
                        group = te["ranks"][:, 0] > a["cut_boundary"]
                        np.testing.assert_array_equal(group, a["group"])
                        w = equal_wells(tr["day"], tr["well"])
                        scale = np.ones(tr["target"].shape[1])
                        if kind == "proteins":
                            scale = np.sqrt(w @ np.square(tr["target"] - w @ tr["target"]))
                        check("output_scale", scale, a["response_scale"])
                        y = te["target"] / scale
                        check("held_outcomes", y, a["y"])
                        fact, common, loss = signed_weights(te, group)
                        truth = fact @ y

                        def measure(p):
                            delta = common @ (p[:, 1] - p[:, 0])
                            mse = np.mean(np.square(delta - truth))
                            factual = loss @ np.mean(np.square(p[rows, te["arm"].astype(int)] - y), axis=1)
                            return dict(truth=truth, pred=delta, mse=mse, factual_mse=factual)

                        for model, vals in exp.items():
                            if model == "swapped_root":
                                continue
                            p = a["pred_" + model]
                            if model not in ("zero", "lookup"):
                                ft, fe = df_features(xt, tr["ranks"], model), df_features(x, te["ranks"], model)
                                for arm in (0, 1):
                                    use = tr["arm"] == arm
                                    wa = equal_wells(tr["day"][use], tr["well"][use])
                                    vx, vy = ft[use], tr["target"][use] / scale
                                    mx, my = wa @ vx, wa @ vy
                                    sx = np.sqrt(wa @ np.square(vx - mx))
                                    sx[sx < 1e-8] = 1
                                    v = (vx - mx) / sx
                                    design = np.vstack((np.sqrt(wa)[:, None] * v, np.sqrt(.1) * np.eye(v.shape[1])))
                                    target = np.vstack((np.sqrt(wa)[:, None] * (vy - my), np.zeros((v.shape[1], vy.shape[1]))))
                                    coef = np.linalg.lstsq(design, target, rcond=None)[0]
                                    check("coefficients", coef, a[f"{model}_{arm}_coef"])
                                    check("held_arm_prediction", (fe - mx) / sx @ coef + my, p[:, arm])
                            obs = measure(p)
                            for name in obs:
                                check("score_" + name, obs[name], vals[name])
                        draws = []
                        for order in a["shuffle_order"]:
                            np.testing.assert_array_equal(np.sort(order), rows)
                            np.testing.assert_array_equal(te["well"][order], te["well"])
                            assert np.all(order != rows)
                            r = np.column_stack((te["ranks"][order, 0], te["ranks"][:, 1]))
                            v = df_features(x, r, "direct_neutral_root")
                            branches = []
                            for arm in (0, 1):
                                pre = f"direct_neutral_root_{arm}_"
                                branches.append((v - a[pre + "mean"]) / a[pre + "scale"] @ a[pre + "coef"] + a[pre + "bias"])
                            draws.append(measure(np.stack(branches, axis=1)))
                        for name in draws[0]:
                            check("shuffle_" + name, np.mean([v[name] for v in draws], axis=0), exp["swapped_root"][name])
    return {"result_files": files, "ridge_refits": counts["coefficients"], "checks": counts,
            "max_abs_errors": errors, "all_source_rows_and_train_dates_match": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paneldir", type=Path)
    ap.add_argument("result", type=Path)
    args = ap.parse_args()
    print(json.dumps(verify(args.paneldir, args.result), indent=2, allow_nan=False))
