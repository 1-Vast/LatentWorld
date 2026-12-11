"""Develop, lock, and evaluate conditional expression changes under study/culture holdout."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from increment import Config, ROUNDS, fit, posterior, predict, ridge


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_panel(file, human):
    with np.load(file, allow_pickle=False) as data:
        panel = {k: data[k] for k in ("rep", "ids", "genes", "groups", "times")}
        if human:
            panel.update({k: data[k] for k in ("culture_ids", "donor_ids", "plate_ids")})
        elif "replicate_ids" in data:
            panel["plate_ids"] = data["replicate_ids"]
    rep = panel["rep"]
    valid = np.isfinite(rep[..., 0])
    if (not np.array_equal(np.isfinite(rep).all(axis=-1), valid)
            or not np.array_equal(np.isfinite(rep).any(axis=-1), valid)):
        raise ValueError("Partly missing replicate measurement")
    if len(set(panel["ids"])) != len(rep) or not np.all(np.diff(panel["times"]) == 24):
        raise ValueError("Need unique trajectory IDs on a 24-hour grid")
    panel["unit"] = panel["culture_ids"] if human else panel["groups"]
    panel["donor"] = panel["donor_ids"] if human else panel["ids"]
    count = valid.sum(2)
    mask = (count[:, :-2] >= 1) & (count[:, 1:-1] >= 1) & (count[:, 2:] >= 1)
    if human:
        mask &= (count[:, :-2] == 2) & (count[:, 1:-1] == 2)
        for row, s in zip(*np.where(mask)):
            ids = panel["plate_ids"][row, s:s+2].flatten().tolist()
            if "" in ids or len(set(ids)) != 4:
                raise ValueError("Need four distinct origin and midpoint plates")
    elif len(np.unique(panel["unit"])) != len(rep):
        raise ValueError("Expected one population trajectory per external study")
    panel["eligible"] = mask
    panel["count"] = count
    return panel


def split(panel, reserve=()):
    eligible = panel["eligible"].any(1)
    groups, donors = panel["unit"], panel["donor"]
    pool = sorted(set(groups[eligible]))
    if len(pool) < 3:
        raise ValueError("Require at least three eligible cultures/studies")
    if not set(reserve).issubset(pool):
        raise ValueError("Reserved groups must all be present")
    for i, outer in enumerate(pool):
        if reserve and outer not in reserve:
            continue
        withheld = eligible & np.isin(groups, reserve or [outer])
        # A joint external panel shares one training/development split across all reserved studies.
        dev_group = next(g for g in pool if g not in reserve) if reserve else pool[(i + 1) % len(pool)]
        test = eligible & (groups == outer)
        dev = eligible & (groups == dev_group) & ~np.isin(donors, donors[withheld])
        train = (eligible & ~withheld & (groups != dev_group)
                 & ~np.isin(donors, donors[dev | withheld]))
        for l, r in ((train, dev), (train, test), (dev, test)):
            if not l.any() or not r.any() or set(donors[l]) & set(donors[r]):
                raise ValueError("Empty or donor-overlapping split")
        yield outer, train, dev, test


def features(panel, train, fixed):
    genes = panel["genes"]
    if fixed:
        obj = json.loads(fixed.read_text(encoding="utf-8"))
        selected = obj["genes_in_prior_order"] if "genes_in_prior_order" in obj else obj["features"]
        lookup = {name: i for i, name in enumerate(genes)}
        pos = np.asarray([lookup[name] for name in selected])
    else:
        raw = np.nanmean(panel["rep"][train], axis=2)
        mean = raw.mean((0, 1))
        keep = np.flatnonzero((mean >= np.median(mean)) & (raw.var((0, 1)) > 1e-12))
        pos = keep[np.argsort(-raw.mean(0).var(0)[keep], kind="stable")[:64]]
    if len(np.unique(pos)) != 64:
        raise ValueError("Require 64 distinct genes")
    raw = panel["rep"][..., pos].astype(float)
    sd = raw.std(-1, keepdims=True)
    if (sd[np.isfinite(sd)] <= 1e-10).any():
        raise ValueError("Constant replicate profile in this fold")
    raw = (raw - raw.mean(-1, keepdims=True)) / sd
    # Equal contribution from each observed replicate, including when counts are odd.
    def average(arr):
        n = np.isfinite(arr[..., 0]).sum(2)
        return np.nansum(arr, axis=2) / np.where(n == 0, np.nan, n)[..., None]
    x = average(raw)
    halves = np.stack((average(raw[:, :, ::2]), average(raw[:, :, 1::2])), axis=2)
    return x, raw, halves, genes[pos]


def query(panel, row_mask, x, halves):
    i, s = np.where(panel["eligible"] & row_mask[:, None])
    o, m, f = (halves[i, s + j] for j in range(3))
    result = dict(ids=panel["ids"][i], groups=panel["unit"][i], donors=panel["donor"][i],
                  stage=s, start_hours=panel["times"][s], x0=x[i, s], middle=x[i, s+1],
                  y=x[i, s+2], origin_plates=o, mid_plates=m, future_plates=f,
                  delta_a=m[:, 0]-o[:, 0], delta_b=m[:, 1]-o[:, 1],
                  replicate_counts=np.stack([panel["count"][i, s+h] for h in range(3)], axis=1))
    if "plate_ids" in panel:
        for h, name in enumerate(("origin_plate_ids", "mid_plate_ids", "future_plate_ids")):
            result[name] = panel["plate_ids"][i, s+h].astype(str)
    return result


def native_parent(repo, x, raw, groups, genes, times):
    """Refit the original stage clock, latent World, horizon transition and reliability R0."""
    import torch
    torch.set_num_threads(1)
    sys.path[:0] = [str(repo), str(repo/"research/time-and-duration/2026-12-02-latent-time10/main"),
                    str(repo/"research/2026-12-03-horizon10"), str(repo/"research/2026-12-03-reliability10")]
    from src.world.physical_time import StageClock
    from model import Config as WorldConfig, fit as fit_world
    from transition import Settings, TimeMaps, learn
    from reliability import Config as ReliabilityConfig, fit as fit_reliability
    if not np.isfinite(x).all():
        raise ValueError("The native comparator requires complete training trajectories")
    clock = StageClock.fit(x, times, feature_names=genes, condition_id="population")
    world = fit_world(x, groups, genes, WorldConfig(rank=15, tail=.85, carry=.86, radius=.7), clock)
    inherited = learn(world, x, groups, Settings(shared=.7, balance=.5, nonlinear=True))
    model = fit_reliability(inherited, world, x, raw, groups, ReliabilityConfig(), TimeMaps)[0]
    keep = {k: world.a[k] for k in ("reference", "clock_reference", "clock_scale", "temperature",
                                     "clock_metric", "basis", "genes", "times")}
    keep.update(tail=np.array(world.c.tail), radius=np.array(world.c.radius), open_scale=model.scale,
                open_map1=model.maps[1], open_map2=model.maps[2],
                open_bend1=model.bend[1], open_bend2=model.bend[2])
    return keep


def score(pred, q):
    error = np.sqrt(np.mean((pred - q["y"])**2, axis=1))
    return float(np.mean([error[q["groups"] == g].mean() for g in np.unique(q["groups"])]))


RIDGE = [(c, lam) for c in (0.5, 1.) for lam in (.01, .08, .4, 2., 10.)]


def full_ridge(q, base, config):
    carry, penalty = config
    ref, s = base["reference"], q["stage"]
    x = q["x0"] - ref[s]
    y = q["y"] - ref[s+2]
    return carry * np.eye(x.shape[1]) + ridge(x, y - carry*x, q["groups"], penalty)


def apply_ridge(x, base, matrix):
    p, ref = posterior(base, x), base["reference"]
    return np.einsum("ns,nsg->ng", p, ref[None, 2:] + (x[:, None] - ref[None, :-2]) @ matrix)


def develop(out, train, dev, native, roles, hashes):
    base = {k: native[k] for k in ("reference", "clock_reference", "clock_scale", "temperature")}
    result, chosen, traces = dict(dev), {}, {}
    cache = {}
    def train_model(cfg):
        if cfg not in cache:
            cache[cfg] = fit(train, base, cfg)
        return cache[cfg]
    for route in ("open", "direct"):
        cfg = Config()
        best = predict(train_model(cfg), dev["x0"])[route]
        result[route+"_r00"] = best
        best_score = score(best, dev)
        traces[route] = []
        for i, (field, value) in enumerate(ROUNDS, 1):
            candidate = replace(cfg, **{field:value})
            pred = predict(train_model(candidate), dev["x0"])[route]
            err = score(pred, dev)
            take = err < best_score - 1e-12
            traces[route].append(dict(round=i, field=field, proposed=asdict(candidate),
                                      incumbent=best_score, candidate=err, accepted=take))
            result[f"{route}_r{i:02}"] = pred
            if take:
                cfg, best, best_score = candidate, pred, err
        result[route] = best
        chosen[route] = asdict(cfg)
        np.savez_compressed(out/(route+"_model.npz"), **train_model(cfg))
    ridge_scores = [score(apply_ridge(dev["x0"], base, full_ridge(train, base, cfg)), dev) for cfg in RIDGE]
    idx = int(np.argmin(ridge_scores))
    np.savez_compressed(out/"native.npz", **native, ridge_map=full_ridge(train, base, RIDGE[idx]))
    result.update(genes=native["genes"])
    np.savez_compressed(out/"dev.npz", **result)
    model_files = ("open_model.npz", "direct_model.npz", "native.npz", "dev.npz")
    save_json(out/"freeze.json", dict(roles=roles, features=native["genes"].tolist(), settings=chosen,
              trace=traces, ridge_config=RIDGE[idx], ridge_dev_scores=ridge_scores, **hashes,
              artifacts={name:digest(out/name) for name in model_files}))


def read_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def swaps(model, q):
    x, groups, stage = q["x0"], q["groups"], q["stage"]
    p, axes, ref = posterior(model, x), model["axes"], model["reference"]
    ri, oi = np.where((groups[:, None] == groups) & (stage[:, None] == stage)
                      & (q["donors"][:, None] != q["donors"]))
    paths = []
    for s in range(p.shape[1]):
        extra = ((x[oi] - ref[s]) @ model["first"][s]) @ axes.T
        mid = x[ri] + ref[s+1] - ref[s] + extra
        final = mid + ref[s+2] - ref[s+1] + ((mid-ref[s+1]) @ model["second"][s+1]) @ axes.T
        paths.append(final)
    pred = np.einsum("ns,sng->ng", p[ri], np.stack(paths))
    mean = np.full_like(x, np.nan)
    for i in np.unique(ri):
        mean[i] = pred[ri == i].mean(0)
    return dict(swap=mean, swap_each=pred, swap_receiver=ri, swap_source=oi)


def evaluate(out, q, roles, hashes, repo):
    lock = json.loads((out/"freeze.json").read_text(encoding="utf-8"))
    if lock["roles"] != roles or any(lock[k] != v for k, v in hashes.items()):
        raise ValueError("Frozen role, feature, script, or input mismatch")
    for name, expected in lock["artifacts"].items():
        if digest(out/name) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    sys.path[:0] = [str(repo/"research/time-and-duration/2026-12-02-latent-time10/main"),
                    str(repo/"research/2026-12-03-horizon10")]
    from model import Config as WorldConfig, World
    from transition import TimeMaps
    model, direct, native = [read_arrays(out/(key+".npz")) for key in ("open_model", "direct_model", "native")]
    if native["genes"].tolist() != lock["features"]:
        raise ValueError("Frozen genes differ from fitted model")
    src = q["x0"]
    result = predict(model, src, ablate=True)
    result["same_direct"] = result["direct"]
    result["direct"] = predict(direct, src)["direct"]
    result["ridge"] = apply_ridge(src, native, native["ridge_map"])
    world = World(WorldConfig(rank=15, tail=.85, carry=.86, radius=.7), native)
    parent = TimeMaps(world, {h:native[f"open_map{h}"] for h in (1, 2)},
                      {h:native[f"open_bend{h}"] for h in (1, 2)}, native["open_scale"])
    result["parent"] = parent.forecast(src, "open")
    result["parent_direct"] = parent.forecast(src, "direct")
    result["oracle"] = predict(model, src, middle=q["middle"])["oracle"]
    result.update(swaps(model, q))
    for name in ("plate_pred24", "plate_extra24", "plate_drift24", "plate_oracle_opposite"):
        result[name] = np.full_like(q["origin_plates"], np.nan)
    for j in (0, 1):
        x = q["origin_plates"][:, j]
        ok = np.isfinite(x[:, 0])
        if ok.any():
            single = predict(model, x[ok])
            for k in ("pred24", "extra24", "drift24"):
                result["plate_"+k][ok, j] = single[k]
        real = q[("delta_b", "delta_a")[j]]
        eligible = ok & np.isfinite(real[:, 0])
        if eligible.any():
            result["plate_oracle_opposite"][eligible, j] = predict(
                model, x[eligible], middle=x[eligible]+real[eligible])["oracle"]
    np.savez_compressed(out/"test.npz", **q, **result, axes=model["axes"], genes=native["genes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "evaluate"))
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--features", type=Path)
    parser.add_argument("--fold", help="Optional single outer culture/study for smoke tests")
    parser.add_argument("--reserve", nargs="+", default=[], help="Joint external groups excluded from all training and selection")
    args = parser.parse_args()
    human = args.study == "cuomo"
    fixed = (args.features or args.repo/"research/2026-12-03-reliability10/sources/human/previous-overlap.json") if human else None
    panel = load_panel(args.panel, human)
    files = [Path(__file__), Path(__file__).with_name("increment.py"),
             args.repo/"research/time-and-duration/2026-12-02-latent-time10/main/model.py", args.repo/"src/world/physical_time.py",
             args.repo/"research/2026-12-03-horizon10/transition.py", args.repo/"research/2026-12-03-reliability10/reliability.py"]
    hashes = dict(panel_sha256=digest(args.panel), code_sha256={f.name:digest(f) for f in files})
    found = False
    for name, tr, dv, te in split(panel, args.reserve):
        if args.fold and name != args.fold:
            continue
        found = True
        out = args.out/args.study/name
        out.mkdir(parents=True, exist_ok=True)
        roles = {k:panel["ids"][mask].tolist() for k, mask in (("train", tr), ("dev", dv), ("test", te))}
        x, raw, halves, genes = features(panel, tr, fixed)
        fold_hashes = dict(hashes, reserved=sorted(args.reserve),
                           feature_sha256=hashlib.sha256("\n".join(genes).encode()).hexdigest())
        if args.phase == "develop":
            native = native_parent(args.repo, x[tr], raw[tr], panel["unit"][tr], genes, panel["times"])
            train, dev = [query(panel, mask, x, halves) for mask in (tr, dv)]
            develop(out, train, dev, native, roles, fold_hashes)
        else:
            evaluate(out, query(panel, te, x, halves), roles, fold_hashes, args.repo)
        print(name, args.phase, flush=True)
    if not found:
        raise ValueError("Unknown outer group")


if __name__ == "__main__":
    main()
