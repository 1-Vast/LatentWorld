"""Fit a training-only gene-axis constraint to archived 48-hour forecasts, then score locked files."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp")
RELIABILITY = ROOT / "lcw_reliability10_20261203"
EXTERNAL = ROOT / "lcw_v5_report10_20261203/external"
PARENT = ROOT / "lcw_increment10_20261203"
sys.path.insert(0, str(RELIABILITY))
from forecast import forecast

STEPS = (0.0, 0.25, 0.5, 1.0)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(x):
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True).clip(1e-8)


def weights(groups):
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (counts[inv] * len(counts))


def rmse(pred, y):
    return np.sqrt(np.mean((pred - y)**2, axis=-1))


def project_axes(row, sample_w, centered=False):
    if centered:
        row = row - sample_w @ row
    _, singular, vh = np.linalg.svd(row * np.sqrt(sample_w[:, None]), full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0] * 1e-10)) if singular[0] > 0 else 0
    return vh[:min(4, rank)].T


def mixture(direct, two_step, axis, r, step):
    delta = two_step - direct
    if axis is not None:
        basis = axis[:, :r]
        delta = (delta @ basis) @ basis.T
    return direct + step * delta


def choose(dev, axis):
    ranks = [0] if axis is None else sorted({min(r, axis.shape[1]) for r in (1, 2, 4)})
    best, choice = np.inf, (0, 0.0)
    for step in STEPS:
        for rank in ranks:
            pred = mixture(dev["ridge"], dev["open"], axis, rank, step)
            loss = float(weights(dev["groups"]) @ rmse(pred, dev["y"]))
            if loss < best - 1e-12:
                best, choice = loss, (rank, step)
    return choice, best


def freeze_one(folder, train, dev, test):
    folder.mkdir(parents=True, exist_ok=False)
    w = weights(train["groups"])
    axes = {"late": project_axes(train["y"] - train["mid"], w),
            "early": project_axes(train["mid"] - train["x0"], w),
            "source": project_axes(train["x0"], w, True),
            "endpoint": project_axes(train["y"], w, True)}
    selected = {}
    forecasts = {k: test[k] for k in ("ridge", "open", "direct", "same_direct", "sham", "groups")}
    for name, axis in [*axes.items(), ("scalar", None)]:
        (r, step), loss = choose(dev, axis)
        selected[name] = dict(rank=r, step=step, dev=loss, available=axis.shape[1] if axis is not None else 64)
        forecasts[name] = mixture(test["ridge"], test["open"], axis, r, step)
    random_r, random_step = selected["late"]["rank"], selected["late"]["step"]
    for seed in range(32):
        random_axes = np.random.default_rng(74100 + seed).normal(size=axes["late"].shape)
        random_axes, _ = np.linalg.qr(random_axes - random_axes.mean(axis=0))
        name = f"random_{seed:02d}"
        axes[name] = random_axes
        (r, step), loss = choose(dev, random_axes)
        selected[name] = dict(rank=r, step=step, dev=loss)
        forecasts[name] = mixture(test["ridge"], test["open"], random_axes, r, step)
        forecasts["matched_" + name] = mixture(test["ridge"], test["open"], random_axes, random_r, random_step)
    write(folder / "selection.json", selected)
    np.savez_compressed(folder / "pred.npz", **forecasts)
    np.savez_compressed(folder / "axes.npz", **axes)


def stationary_training(panel, fold, group_name):
    lock = json.loads((fold / "freeze.json").read_text())
    take = np.isin(panel["ids"], lock["roles"]["train"])
    idx = [panel["genes"].tolist().index(g) for g in lock["features"]]
    train_x = normalize(panel["x"][take][:, :, idx].astype(float))
    groups = panel[group_name][take]
    rr, stage = np.where(np.isfinite(train_x[:, :-2, 0]) & np.isfinite(train_x[:, 1:-1, 0]) &
                         np.isfinite(train_x[:, 2:, 0]))
    train = {"x0": train_x[rr, stage], "mid": train_x[rr, stage + 1], "y": train_x[rr, stage + 2],
             "groups": groups[rr]}
    base = dict(np.load(fold / "base.npz"))
    for head in ("open", "direct"):
        base.update({head + "_" + k: v for k, v in np.load(fold / (head + ".npz")).items()})
    config = json.loads(str(base["config"]))
    base.update(tail=config["tail"], radius=config["radius"])
    ref = base["reference"]
    carry = (0.5, 1.0)[lock["ridge"]["ridge"] // 5]
    penalty = (0.01, 0.08, 0.4, 2., 10.)[lock["ridge"]["ridge"] % 5]
    x0 = (train_x - ref)[:, :-2].reshape(-1, 64)
    y = (train_x - ref)[:, 2:].reshape(-1, 64)
    wt = np.repeat(weights(groups), train_x.shape[1] - 2)
    wt /= wt.sum()
    gram = x0.T @ (wt[:, None] * x0)
    ridge = carry * np.eye(64) + np.linalg.solve(gram + penalty * np.trace(gram) * np.eye(64),
                                               x0.T @ (wt[:, None] * (y - carry * x0)))
    def predict(x):
        pred = forecast(base, x, base["genes"])
        p = pred["origin_probability"]
        return dict(ridge=np.einsum("ns,nsg->ng", p, ref[2:] + (x[:, None] - ref[:-2]) @ ridge),
                    open=pred["prediction"][:, -1])
    d = np.load(fold / "dev.npz")
    q = np.load(fold / "results.npz")
    dev = dict(**predict(d["x0"]), y=d["y"], groups=d["groups"])
    test = dict(**predict(q["x0"]), groups=q["groups"])
    for k in ("ridge", "open"):
        np.testing.assert_allclose(test[k], q[k], atol=1e-9, rtol=0)
    np.testing.assert_allclose(dev["open"], d["open"], atol=1e-9, rtol=0)
    for k in ("direct", "same_direct", "sham"):
        test[k] = q[k]
    return train, dev, test


def external_training():
    sys.path.insert(0, str(EXTERNAL))
    from external import forecast as predict
    m = np.load(EXTERNAL / "external-model.npz")
    old = PARENT / "runs/muscle_strict/GSE11415"
    lock = json.loads((old / "freeze.json").read_text())
    p = np.load(PARENT / "source/muscle_strict.npz")
    genes = p["genes"].tolist()
    pos = [genes.index(g) for g in m["genes"]]
    take = np.isin(p["ids"], lock["roles"]["train"])
    z = np.nanmean(normalize(p["rep"][take][:, :, :, pos].astype(float)), axis=2)
    tr = dict(x0=z[:, 0], mid=z[:, 1], y=z[:, 2], groups=p["groups"][take])
    d = np.load(old / "dev.npz")
    dp = predict(d["x0"][0], m)
    dev = dict(open=dp["open"][None], ridge=dp["ridge"][None], y=d["y"], groups=d["groups"])
    opened, ridge, direct, sham, groups = [], [], [], [], []
    for study in ("GSE108503", "GSE309939"):
        f = np.load(EXTERNAL / (study + "_prediction.npz"))
        values = predict(f["x0"], m)
        for name, batch in (("open", opened), ("ridge", ridge), ("direct", direct), ("skip", sham)):
            np.testing.assert_allclose(f[name], values[name], rtol=0, atol=1e-10)
            batch.append(f[name])
        groups.append(study)
    return tr, dev, dict(open=np.stack(opened), ridge=np.stack(ridge), direct=np.stack(direct),
                         same_direct=np.stack(direct), sham=np.stack(sham), groups=np.array(groups))


def freeze(root):
    root.mkdir(parents=True, exist_ok=False)
    sources = {}
    for mode in ("runs", "runs-hash"):
        for study in ("adipose", "muscle", "cuomo"):
            group_key = "culture_ids" if study == "cuomo" else "groups"
            for fold in sorted((RELIABILITY / mode / study).glob("*/freeze.json")):
                key = f"{mode}_{study}_{fold.parent.name}"
                with np.load(RELIABILITY / "source" / (study + ".npz")) as panel:
                    freeze_one(root / key, *stationary_training(panel, fold.parent, group_key))
                sources[key] = str(fold.parent)
    freeze_one(root / "external_muscle", *external_training())
    sources["external_muscle"] = str(EXTERNAL)
    write(root / "sources.json", sources)
    write(root / "hashes.json", {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()})


def score(root):
    for name, expected in json.loads((root / "hashes.json").read_text()).items():
        assert digest(root / name) == expected
    records = {}
    for key, src in json.loads((root / "sources.json").read_text()).items():
        f = root / key
        p = np.load(f / "pred.npz")
        if key == "external_muscle":
            sys.path.insert(0, str(EXTERNAL))
            from external import mean_profile
            ys = []
            for s in p["groups"]:
                prev = np.load(EXTERNAL / (s + "_prediction.npz"))
                obs = np.load(EXTERNAL / (s + "_end.npz"))
                ys.append(mean_profile(obs, prev["genes"], prev["background"]))
            y = np.stack(ys)
        else:
            obs = np.load(Path(src) / "results.npz")
            np.testing.assert_array_equal(p["groups"], obs["groups"])
            y = obs["y"]
        sel = json.loads((f / "selection.json").read_text())
        axis = np.load(f / "axes.npz")["late"][:, :sel["late"]["rank"]]
        axes_delta = ((p["open"] - p["ridge"]) @ axis) @ axis.T
        for g in np.unique(p["groups"]):
            rows = p["groups"] == g
            scores = {k: float(rmse(p[k][rows], y[rows]).mean()) for k in p.files if k != "groups"}
            remainder = y[rows] - p["ridge"][rows]
            direct_delta = axes_delta[rows]
            cosine = float(np.sum(remainder * direct_delta) /
                           max(np.linalg.norm(remainder) * np.linalg.norm(direct_delta), 1e-12))
            records[key + "/" + g] = dict(scores=scores, late=sel["late"], scalar=sel["scalar"],
                cosine_to_needed_correction=cosine, n=len(remainder),
                correction_rms=float(np.sqrt(np.mean((p["late"][rows]-p["ridge"][rows])**2))))
    write(root.parent / "scores.json", records)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("command", choices=["freeze", "score"])
    args.add_argument("locked_dir", type=Path)
    a = args.parse_args()
    (freeze if a.command == "freeze" else score)(a.locked_dir)
