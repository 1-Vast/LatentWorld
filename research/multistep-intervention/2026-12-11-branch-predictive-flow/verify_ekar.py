"""Replay the two-dose EKAR predictions and the training-only geometry from source rows."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


QUANTILES = [0.25, 0.5, 0.75]
HORIZONS = [1, 3, 7]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10, equal_nan=True)


def panel(path):
    with np.load(path, allow_pickle=False) as d:
        blocks = np.column_stack([d["y"][:, j:j + 5].mean(1) for j in range(34, 189, 5)])
        eligible = np.flatnonzero(np.isfinite(blocks).all(1))
        plate = d["plate"].astype(str)[eligible]
        well = d["well"].astype(str)[eligible]
        arm = d["arm"].astype(str)[eligible]
        day = d["date" if "date" in d else "plate"].astype(str)[eligible]
        return dict(b=blocks[eligible], day=day, a=(arm == "inhibit").astype(int),
                    well=np.array([f"{p}/{w}" for p, w in zip(plate, well)]),
                    source=d["source_row"][eligible], row=eligible)


def curves_by_stratum(d, indices, weights):
    b = d["b"][indices]
    thresholds = weights["cutoffs"]
    strata = (b[:,2] > thresholds[0]).astype(int)*2 + ((b[:,2]-b[:,1]) > thresholds[1])
    change = (b[:,23:] - b[:,22:23]) / float(weights["scale"])
    profiles = {}
    for day, arm, g in itertools.product(np.unique(d["day"][indices]), (0,1), range(4)):
        sel = (d["day"][indices] == day) & (d["a"][indices] == arm) & (strata == g)
        values = []
        for well in np.unique(d["well"][indices][sel]):
            rows = sel & (d["well"][indices] == well)
            if rows.sum() >= 4:
                values.append(np.quantile(change[rows][:,HORIZONS], QUANTILES, axis=0))
        if values:
            profiles[day,arm,g] = np.mean(values, axis=0)
    return profiles


def verify_targets(d, held, w):
    ids = np.flatnonzero(d["day"] != held)
    np.testing.assert_array_equal(w["training_source_rows"], d["source"][ids])
    days = sorted(np.unique(d["day"][ids]))
    assert days == sorted(w["training_dates"].tolist()) and len(days) == 2
    profiles = curves_by_stratum(d, ids, w)
    cross = np.full((6,2), np.nan)
    pairs = list(itertools.combinations(range(4), 2))
    np.testing.assert_array_equal(w["pair_ids"], pairs)
    for i, (g, j) in enumerate(pairs):
        for a in (0,1):
            if all((day,a,s) in profiles for day in days for s in (g,j)):
                first, second = [profiles[day,a,g] - profiles[day,a,j] for day in days]
                cross[i,a] = np.vdot(first, second)/first.size
    close(cross, w["cross_arm"])
    close(np.maximum(0, np.max(cross, axis=1)), w["target"])


def step(z, mu, rate):
    return z + (mu-z)*(-np.expm1(-rate))


def replay(data, day, w, archive, report):
    idx = np.flatnonzero(data["day"] == day)
    b, a, well = [data[k][idx] for k in ("b", "a", "well")]
    source = data["source"][idx]
    for k, x in (("source_row",source), ("panel_row",data["row"][idx]), ("arm",a), ("well",well)):
        np.testing.assert_array_equal(archive[k], x)
    truth = b[:,23:] - b[:,22:23]
    close(truth, archive["truth_delta"])
    x, obs = b[:,:3], b[:,20:23]
    close(x, archive["origin"])
    close(obs, archive["observed_cut"])
    donor = np.arange(len(x))
    for label in np.unique(well):
        members = np.flatnonzero(well == label)
        donor[members] = np.r_[members[-1], members[:-1]]
    np.testing.assert_array_equal(source[donor], archive["donor_source_row"])
    pred = {}
    models = ("plain","metric","response") if "response_E" in w.files else ("plain","metric")
    for model in models:
        e, mu, k = [w[model+"_"+key] for key in ("E","mu","k")]
        origin = (x-w["center"]) @ e / w["scale"]
        prev, levels = origin.copy(), []
        for i in range(20):
            prev = step(prev, mu[0], k[0])
            close(prev, archive[model+"_prefix_z"][:,i])
            levels.append(x[:,2] + (prev-origin).sum(1)*w["scale"])
        mid = prev.copy()
        update = mid + (obs-np.column_stack(levels[-3:])) @ e / w["scale"]
        for mode, start in (("open",mid), ("swap",origin+(mid-origin)[donor]), ("update",update), ("skip",origin)):
            label = model+"_"+mode
            close(archive[label+"_cut_z"], start)
            forecast = []
            for arm in (0,1):
                z = start.copy()
                path = []
                for i in range(8):
                    z = step(z, mu[arm], k[arm])
                    close(z, archive[label+"_arm_z"][:,arm,i])
                    path.append((z-start).sum(1)*w["scale"])
                forecast.append(np.column_stack(path))
            pred[label] = np.stack(forecast, axis=1)
    for name, features in (("direct",x), ("direct_update",np.column_stack((x,obs)))):
        arms = []
        for arm in (0,1):
            mean, scale, coef, bias = [w[f"{name}_{arm}_{s}"] for s in ("mean","scale","coef","bias")]
            arms.append(((features-mean)/scale) @ coef + bias)
        pred[name] = np.stack(arms, axis=1)
    pred["common"] = np.broadcast_to(np.stack((w["common_0"],w["common_1"])), (len(x),2,8))

    def arm_mean(values, arm):
        values_in_wells = [values[well == v].mean(0) for v in np.unique(well[a == arm])]
        return np.mean(values_in_wells, axis=0)

    observed = arm_mean(truth,1)-arm_mean(truth,0)
    close(report["observed_branch"], observed)
    assert set(pred) == set(report["scores"])
    for name, both in pred.items():
        close(both, archive[name+"_arm_delta"])
        factual = both[np.arange(len(a)),a]
        diff = both[:,1]-both[:,0]
        standardized = (arm_mean(diff,0)+arm_mean(diff,1))/2
        measured_mix = arm_mean(factual,1)-arm_mean(factual,0)
        metrics = report["scores"][name]
        close(metrics["shared_branch_rmse"], np.mean((standardized-observed)**2)**.5)
        close(metrics["factual_branch_rmse"], np.mean((measured_mix-observed)**2)**.5)
        err2 = (factual-truth)**2
        close(metrics["change_rmse"], np.mean([arm_mean(err2,i).mean() for i in (0,1)])**.5)
        qw = []
        for arm in (0,1):
            vals = []
            for v in np.unique(well[a == arm]):
                r = well == v
                delta = np.quantile(factual[r][:,HORIZONS],QUANTILES,axis=0)-np.quantile(truth[r][:,HORIZONS],QUANTILES,axis=0)
                vals.append(np.mean(delta**2))
            qw.append(np.mean(vals))
        close(metrics["quantile_rmse"], np.mean(qw)**.5)
    return dict(cells=len(a), wells=len(np.unique(well)), arms=2, suffix_blocks=8, methods=len(pred))


def main(root, panels):
    summary = json.loads((root/"summary.json").read_text())
    result = {}
    for dose in ("dose10","dose1"):
        path = panels/(dose+".npz")
        assert fingerprint(path) == summary["panel_sha256"][dose]
        d = panel(path)
        result[dose] = {}
        for day in np.unique(d["day"]):
            fold = root/f"held_{day}"
            weights = fold/"weights.npz"
            full = fold/(dose+"_predictions.npz")
            assert fingerprint(weights) == summary["fits"][day]["weights_sha256"]
            assert fingerprint(full) == summary["test"][dose][day]["prediction_sha256"]
            with np.load(weights, allow_pickle=False) as w, np.load(full, allow_pickle=False) as arch:
                if dose == "dose10":
                    verify_targets(d, day, w)
                result[dose][day] = replay(d, day, w, arch, summary["test"][dose][day])
    out = dict(verified=True, summary_sha256=fingerprint(root/"summary.json"),
               verifier_sha256=fingerprint(Path(__file__)), cases=result,
               scope="Archived panels, held-out cell-to-well assignments, training-only targets, states, all forecasts and four day-level metrics. Upstream microscopy and optimizer trajectories outside this replay.")
    (root/"verification.json").write_text(json.dumps(out, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--panels", type=Path, required=True)
    args = cli.parse_args()
    main(args.run, args.panels)
