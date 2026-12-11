"""Frozen-dose EKAR experiment. One cut state feeds both factual treatment queries."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus


Q = np.array([.25, .50, .75])
H = np.array([1, 3, 7])  # zero-based post-cut block index: 1, 2 and 4 hours
ARMS = ("continue", "inhibit")
PAIRS = list(itertools.combinations(range(4), 2))
EPOCHS = 100


def load(path):
    with np.load(path, allow_pickle=False) as f:
        y = f["y"]
        day = f["date" if "date" in f else "plate"].astype(str)
        plate, well, arm = [f[k].astype(str) for k in ("plate", "well", "arm")]
        source = f["source_row"]
        if y.ndim != 2 or y.shape[1] < 189 or len(np.unique(source)) != len(y):
            raise ValueError(f"Invalid frame or source row axis in {path}")
        b = y[:, 34:189].astype(float).reshape(len(y), 31, 5).mean(2)
    unit = np.char.add(np.char.add(plate, "/"), well)
    complete = np.isfinite(b).all(1)
    groups = np.unique(np.column_stack((day, unit, arm)), axis=0)
    coverage = []
    for d, w, a in groups:
        mask = (day == d) & (unit == w)
        if not np.all(arm[mask] == a) or a not in ARMS:
            raise ValueError(f"Ambiguous arm for {d}/{w}")
        coverage.append(dict(day=d, well=w, arm=a, raw=int(mask.sum()), complete=int(sum(mask & complete))))
    values = dict(blocks=b, day=day, well=unit, plate=plate, arm=(arm == "inhibit").astype(int),
                  panel_row=np.arange(len(b)), source_row=source)
    return {k: v[complete] for k, v in values.items()}, coverage


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def weights(d):
    # Equal dates, then arms, then actual wells, then eligible cells in a well.
    out = np.zeros(len(d["day"]))
    days = np.unique(d["day"])
    for day in days:
        for a in range(2):
            mask = (d["day"] == day) & (d["arm"] == a)
            wells = np.unique(d["well"][mask])
            if not len(wells):
                raise ValueError(f"No training well for {day}/{ARMS[a]}")
            for w in wells:
                sel = mask & (d["well"] == w)
                out[sel] = 1 / (len(days)*2*len(wells)*sel.sum())
    return out


def groups(x, cutoffs):
    return (2*(x[:, 2] > cutoffs[0]) + (x[:, 2]-x[:, 1] > cutoffs[1]).astype(int)).astype(int)


def weighted_median(x, w):
    order = np.argsort(x, kind="stable")
    return x[order[np.searchsorted(np.cumsum(w[order]), w.sum()/2)]]


def observation_groups(d, labels):
    out, counts = {}, []
    for day in np.unique(d["day"]):
        for a, g in itertools.product(range(2), range(4)):
            mask = (d["day"] == day) & (d["arm"] == a) & (labels == g)
            sets = []
            for well in np.unique(d["well"][(d["day"] == day) & (d["arm"] == a)]):
                ids = np.flatnonzero(mask & (d["well"] == well))
                counts.append(dict(day=day, arm=ARMS[a], stratum=g, well=well, cells=len(ids),
                                   quantiles_available=len(ids) >= 4))
                if len(ids) >= 4:
                    sets.append(ids)
            if sets:
                out[(day, a, g)] = sets
    return out, counts


def quantile_panel(x, indices):
    return {k: np.mean([np.quantile(x[i], Q, axis=0) for i in sets], axis=0) for k, sets in indices.items()}


def distance_targets(d, labels, outcome):
    indices, counts = observation_groups(d, labels)
    panel = quantile_panel(outcome[:, H], indices)
    dates = np.unique(d["day"])
    distances = np.full((6, 2), np.nan)
    for k, (g, j) in enumerate(PAIRS):
        for a in range(2):
            if all((day, a, s) in panel for day in dates for s in (g, j)):
                diffs = [panel[day, a, g]-panel[day, a, j] for day in dates]
                distances[k, a] = np.mean(diffs[0]*diffs[1])
    # A missing arm never becomes a zero, and the support is fixed before optimization.
    supported = np.isfinite(distances).all(1)
    target = np.full(6, np.nan)
    target[supported] = np.maximum(distances[supported], 0).max(1)
    return indices, counts, distances, target


def tt(x):
    return torch.as_tensor(x, dtype=torch.float64)


def rates(raw):
    positive = softplus(raw)
    return torch.stack((positive[:, 0], positive[:, 0]+positive[:, 1]), dim=1)


def flow(z, mu, k, hours):
    # hours counted in 30-minute units; the singleton time dimension is retained.
    return mu+(z[:, None, :]-mu)*torch.exp(-hours[None, :, None]*k)


def latent_profiles(z, indices, days, required):
    # Each stratum is standardized across both arm populations before branching.
    out = {}
    for g in required:
        by_arm_day = []
        for day, a in itertools.product(days, range(2)):
            pieces = [torch.quantile(z[i], tt(Q), dim=0) for i in indices[day, a, g]]
            by_arm_day.append(torch.stack(pieces).mean(0))
        out[g] = torch.stack(by_arm_day).mean(0)
    return out


def ridge(x, y, w):
    mean = w @ x
    scale = np.sqrt(w @ (x-mean)**2)
    scale[scale < 1e-8] = 1
    v, bias = (x-mean)/scale, w @ y
    coef = np.linalg.solve(v.T@(w[:, None]*v)+.01*np.eye(v.shape[1]), v.T@(w[:, None]*(y-bias)))
    return mean, scale, coef, bias


def fit(d):
    b, w = d["blocks"], weights(d)
    days = np.unique(d["day"])
    if len(days) != 2:
        raise ValueError("Each fit requires two whole source dates")
    x = b[:, :3]
    center = w @ x[:, 2]
    scale = max(np.sqrt(w @ (x[:, 2]-center)**2), 1e-6)
    cuts = np.array([weighted_median(x[:, 2], w), weighted_median(x[:, 2]-x[:, 1], w)])
    truth = b[:, 23:]-b[:, 22:23]
    indices, support, cross, targets = distance_targets(d, groups(x, cuts), truth/scale)
    valid = np.flatnonzero(np.isfinite(targets))
    required = sorted({g for idx in valid for g in PAIRS[idx]})
    out = dict(center=center, scale=scale, cutoffs=cuts, pair_ids=np.array(PAIRS),
               training_dates=days, training_source_rows=d["source_row"], cross_arm=cross, target=targets)
    start, prefix, delta, wt = map(tt, ((x-center)/scale, (b[:, 3:23]-x[:, 2:3])/scale, truth/scale, w))
    time_pre, time_post = tt(np.arange(1, 21)), tt(np.arange(1, 9))
    for name, penalty in (("plain", 0.), ("metric", 1.)):
        E = tt([[.15, -.25], [.20, -.15], [.45, .45]]).requires_grad_()
        mu = tt([[0., 0.], [-.5, -.25]]).requires_grad_()
        raw = tt([[-3.5, -1.5], [-3., -1.]]).requires_grad_()
        opt = torch.optim.Adam([E, mu, raw], lr=.025)
        trace = []
        for _ in range(EPOCHS):
            opt.zero_grad()
            k = rates(raw)
            z0 = start @ E
            pre = flow(z0, mu[0], k[0], time_pre)
            mid = pre[:, -1]
            after = flow(mid, mu[d["arm"]][:, None], k[d["arm"]][:, None], time_post)
            prefix_loss = wt @ ((pre-z0[:, None]).sum(2)-prefix).square().mean(1)
            suffix_loss = wt @ ((after-mid[:, None]).sum(2)-delta).square().mean(1)
            geom = tt(0.)
            if len(valid):
                profiles = latent_profiles(mid, indices, days, required)
                distances = torch.stack([(profiles[PAIRS[j][0]]-profiles[PAIRS[j][1]]).square().mean() for j in valid])
                goal = tt(targets[valid])
                geom = (distances-goal).square().mean()/goal.square().mean().clamp_min(.01)
            loss = prefix_loss + suffix_loss + penalty*geom
            loss.backward()
            opt.step()
            trace.append([prefix_loss.item(), suffix_loss.item(), geom.item()])
        for key, val in (("E", E), ("mu", mu), ("k", rates(raw))):
            out[name+"_"+key] = val.detach().numpy().copy()
        out[name+"_trace"] = np.array(trace)
    for a in range(2):
        sel = d["arm"] == a
        wa = w[sel]/w[sel].sum()
        out[f"common_{a}"] = wa @ truth[sel]
        for name, features in (("direct", x), ("direct_update", np.c_[x, b[:, 20:23]])):
            for k, v in zip(("mean","scale","coef","bias"), ridge(features[sel], truth[sel], wa)):
                out[f"{name}_{a}_{k}"] = v
    return out, support


def propagate(z, mu, k, steps):
    steps = np.atleast_1d(steps)
    return mu+(z[:, None]-mu)*np.exp(-steps[None, :, None]*k)


def predictions(d, w):
    b, n = d["blocks"], len(d["blocks"])
    x, measured = b[:, :3], b[:, 20:23]
    out = {k: v for k, v in d.items() if k != "blocks"}
    out.update(origin=x, observed_cut=measured, prefix_truth=b[:, 3:23], post_truth=b[:, 23:],
               truth_delta=b[:, 23:]-b[:, 22:23], stratum=groups(x, w["cutoffs"]))
    donor = np.arange(n)
    for well in np.unique(d["well"]):
        ids = np.flatnonzero(d["well"] == well)
        donor[ids] = np.roll(ids, 1)
    out["donor_source_row"] = d["source_row"][donor]
    methods = {}
    for name in ("plain", "metric"):
        E, mu, k = [w[name+"_"+s] for s in ("E","mu","k")]
        z0 = ((x-w["center"])/w["scale"]) @ E
        pre = propagate(z0, mu[0], k[0], np.arange(1,21))
        mid = pre[:, -1]
        prefix_readout = x[:, 2:3]+w["scale"]*(pre-z0[:,None]).sum(2)
        update = mid + ((measured-prefix_readout[:, -3:])/w["scale"]) @ E
        out[name+"_z0"], out[name+"_prefix_z"] = z0, pre
        out[name+"_prefix_readout"] = prefix_readout
        mid_half = propagate(pre[:, 9], mu[0], k[0], [10])[:, 0]
        np.testing.assert_allclose(mid, mid_half, rtol=1e-11, atol=1e-12)
        for mode, z in (("open",mid), ("swap",z0+(mid-z0)[donor]), ("update",update), ("skip",z0)):
            key = name+"_"+mode
            out[key+"_cut_z"] = z
            end = np.stack([propagate(z, mu[a], k[a], np.arange(1,9)) for a in range(2)], axis=1)
            methods[key] = w["scale"]*(end-z[:,None,None]).sum(3)
            out[key+"_arm_z"] = end
            for a in range(2):
                split = propagate(end[:, a, 3], mu[a], k[a], np.arange(1,5))
                np.testing.assert_allclose(split, end[:, a, 4:], rtol=1e-11, atol=1e-12)
    methods["common"] = np.broadcast_to(np.stack([w[f"common_{a}"] for a in range(2)]), (n,2,8))
    for name, features in (("direct",x), ("direct_update",np.c_[x,measured])):
        arms = []
        for a in range(2):
            m,s,C,v = [w[f"{name}_{a}_{k}"] for k in ("mean","scale","coef","bias")]
            arms.append((features-m)/s @ C + v)
        methods[name] = np.stack(arms, axis=1)
    for name, delta in methods.items():
        if not np.isfinite(delta).all():
            raise ValueError(f"Nonfinite prediction: {name}")
        out[name+"_arm_delta"] = delta
    return out, methods


def summarize(d, p, methods):
    truth, arm, n = p["truth_delta"], d["arm"], len(d["arm"])
    indices, coverage = observation_groups(d, p["stratum"])
    wells = {str(w): np.flatnonzero(d["well"] == w) for w in np.unique(d["well"])}
    well_arm = {w: int(arm[ids[0]]) for w, ids in wells.items()}
    w = weights(d)  # equal arms and equal wells per arm on the held-out date
    means = np.stack([2*w[arm == a] @ truth[arm == a] for a in range(2)])
    contrast = means[1]-means[0]
    score, well_score = {}, {u: {} for u in wells}
    for name, delta in methods.items():
        factual = delta[np.arange(n), arm]
        arm_mse, arm_quantile = [], []
        for a in range(2):
            a_mse, a_quantile = [], []
            for well, ids in wells.items():
                if well_arm[well] != a:
                    continue
                err = factual[ids]-truth[ids]
                qerr = np.quantile(factual[ids][:, H], Q, axis=0)-np.quantile(truth[ids][:, H], Q, axis=0)
                mse, qmse = float(np.mean(err**2)), float(np.mean(qerr**2))
                well_score[well][name] = dict(change_rmse=np.sqrt(mse), quantile_rmse=np.sqrt(qmse))
                a_mse.append(mse)
                a_quantile.append(qmse)
            arm_mse.append(np.mean(a_mse))
            arm_quantile.append(np.mean(a_quantile))
        factual_branch = 2*w[arm == 1]@factual[arm == 1] - 2*w[arm == 0]@factual[arm == 0]
        shared_branch = w @ (delta[:,1]-delta[:,0])
        obsq, predq = quantile_panel(truth[:, H], indices), quantile_panel(factual[:, H], indices)
        by_stratum = {f"{ARMS[a]}/{g}": float(np.sqrt(np.mean((predq[k]-obsq[k])**2)))
                      for k in indices for _,a,g in [k]}
        score[name] = dict(change_rmse=float(np.sqrt(np.mean(arm_mse))),
            change_rmse_by_arm=np.sqrt(arm_mse).tolist(), quantile_rmse=float(np.sqrt(np.mean(arm_quantile))),
            quantile_rmse_by_arm=np.sqrt(arm_quantile).tolist(), conditional_quantile_rmse=by_stratum,
            factual_branch_rmse=float(np.sqrt(np.mean((factual_branch-contrast)**2))),
            shared_branch_rmse=float(np.sqrt(np.mean((shared_branch-contrast)**2))),
            factual_branch=factual_branch.tolist(), shared_branch=shared_branch.tolist())
    return dict(cells=n, wells={u:dict(arm=ARMS[well_arm[u]], cells=len(wells[u]), scores=z)
                              for u,z in well_score.items()}, stratum_support=coverage,
                observed_arm_delta=means.tolist(), observed_branch=contrast.tolist(), scores=score)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    torch.set_num_threads(1)
    path = args.panels/"dose10.npz"
    source, included = load(path)
    days = np.unique(source["day"])
    if len(days) != 3:
        raise ValueError("Expected three independent experimental days")
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(panel_sha256={"dose10": sha(path)}, script_sha256=sha(Path(__file__)),
                  source_support={"dose10": included}, fits={}, test={}, macro={})
    for day in days:
        fold = args.out/f"held_{day}"
        fold.mkdir(exist_ok=True)
        w, support = fit(subset(source, source["day"] != day))
        np.savez_compressed(fold/"weights.npz", **w)
        valid = np.isfinite(w["target"])
        report["fits"][day] = dict(training_days=w["training_dates"].tolist(),
            supports=support, cutoffs=w["cutoffs"].tolist(), pairs=np.asarray(PAIRS)[valid].tolist(),
            target=w["target"][valid].tolist(), unsupported_pairs=np.asarray(PAIRS)[~valid].tolist(),
            zero_target_pairs=np.asarray(PAIRS)[valid & (w["target"] == 0)].tolist(),
            weights_sha256=sha(fold/"weights.npz"))
    # All fitted source-fold weights have been serialized before the dose-transfer panel is opened.
    for dose in ("dose10","dose1"):
        if dose == "dose10":
            data = source
        else:
            path = args.panels/"dose1.npz"
            data, included = load(path)
            report["source_support"][dose], report["panel_sha256"][dose] = included, sha(path)
        if not np.array_equal(np.unique(data["day"]), days):
            raise ValueError(f"Dates differ in {dose}")
        rows = {}
        for day in days:
            fold = args.out/f"held_{day}"
            test = subset(data, data["day"] == day)
            with np.load(fold/"weights.npz", allow_pickle=False) as w:
                p, methods = predictions(test, w)
                rows[day] = summarize(test, p, methods)
            dest = fold/(dose+"_predictions.npz")
            np.savez_compressed(dest, **p)
            rows[day]["prediction_sha256"] = sha(dest)
        report["test"][dose] = rows
        keys = ("change_rmse","quantile_rmse","shared_branch_rmse","factual_branch_rmse")
        report["macro"][dose] = {m:{k:float(np.mean([r["scores"][m][k] for r in rows.values()]))
                                    for k in keys} for m in methods}
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args())
