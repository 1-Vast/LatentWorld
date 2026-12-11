"""Freeze forecasts from origin-only queries; score against outcomes separately."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from phase import StudyForecast, error, fit_predict, rollout, transform_middle


ARCHIVE = Path("/root/autodl-tmp/lcw_reliability10_20261203")
EXTERNAL = Path("/root/autodl-tmp/lcw_v5_report10_20261203/external")
STRICT = Path("/root/autodl-tmp/lcw_increment10_20261203")
CONTROLS = ("carry", "direct_sweep", "lupts", "shared_stage", "selected")


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(x):
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True).clip(1e-8)


def folds():
    for mode in ("runs", "runs-hash"):
        for tissue in ("adipose", "muscle"):
            for freeze in sorted((ARCHIVE / mode / tissue).glob("*/freeze.json")):
                yield f"{mode}_{tissue}_{freeze.parent.name}", freeze.parent
    yield "external_muscle", EXTERNAL


def training(fold):
    if fold == EXTERNAL:
        parent = STRICT / "runs/muscle_strict/GSE11415"
        lock = json.loads((parent / "freeze.json").read_text())
        frozen = np.load(EXTERNAL / "external-model.npz")
        panel = np.load(STRICT / "source/muscle_strict.npz")
        genes = frozen["genes"].tolist()
        idx = [panel["genes"].tolist().index(g) for g in genes]
        take = np.isin(panel["ids"], lock["roles"]["train"])
        train = np.nanmean(normalize(panel["rep"][take][:, :, :, idx].astype(float)), axis=2)
        dev = np.load(parent / "dev.npz")
        names = ["GSE108503", "GSE309939"]
        q = [np.load(EXTERNAL / (name + "_prediction.npz")) for name in names]
        old = {k: np.stack([row[k] for row in q]) for k in ("open", "direct", "ridge", "skip")}
        old["sham"] = old.pop("skip")
        query = np.stack([row["x0"] for row in q])
        return train, dev["x0"], dev["y"], query, genes, names, old
    lock = json.loads((fold / "freeze.json").read_text())
    panel = np.load(ARCHIVE / "source" / (fold.parent.name + ".npz"))
    genes = lock["features"]
    idx = [panel["genes"].tolist().index(g) for g in genes]
    take = np.isin(panel["ids"], lock["roles"]["train"])
    train = normalize(panel["x"][take][:, :, idx].astype(float))
    dev = np.load(fold / "dev.npz")
    q = np.load(fold / "results.npz")
    old = {k:q[k] for k in ("open", "same_direct", "direct", "ridge", "sham")}
    return train, dev["x0"], dev["y"], q["x0"], genes, q["groups"].tolist(), old


def freeze(root):
    root.mkdir(parents=True, exist_ok=False)
    for key, fold in folds():
        target = root / key
        target.mkdir()
        train, dx, dy, query, genes, groups, old = training(fold)
        engine = StudyForecast(train, dx, dy, query)
        arrays = dict(train=train, dev_x=dx, dev_y=dy, x=query, groups=groups, genes=genes)
        spec = {}
        for method in [*range(1, 9), *CONTROLS]:
            y, mid, config = engine.get(method)
            label = str(method)
            arrays[label] = y
            arrays["m_" + label] = mid
            spec[label] = config
        cfg = spec["selected"]
        for i in range(16):
            changed = transform_middle(train, 7741 + i)
            model = StudyForecast(changed, dx, dy, query)
            label = f"shuffle_{i:02d}"
            arrays[label], _, spec[label] = model.get("selected")
            factors = model.learned_gains(cfg["carry"]) if cfg["index"] == 8 else (1.0, 1.0)
            arrays[label + "_fixed"] = rollout(query, model.parts, cfg["index"], cfg["carry"],
                                                cfg["scale"], factors)[0]
        arrays["linear_mid"], _, spec["linear_mid"] = fit_predict(train, dx, dy, query, "linear_mid")
        for name, pred in old.items():
            arrays["archive_" + name] = pred
        np.savez_compressed(target / "predictions.npz", **arrays)
        write(target / "config.json", spec)
    write(root / "lock.json", {str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file()})


def outcomes(fold):
    if fold == EXTERNAL:
        sys.path.insert(0, str(EXTERNAL))
        from external import mean_profile
        values = []
        for name in ("GSE108503", "GSE309939"):
            pred = np.load(EXTERNAL / (name + "_prediction.npz"))
            obs = np.load(EXTERNAL / (name + "_end.npz"))
            values.append(mean_profile(obs, pred["genes"], pred["background"]))
        return np.stack(values)
    return np.load(fold / "results.npz")["y"]


def score(root):
    saved = json.loads((root / "lock.json").read_text())
    for file, value in saved.items():
        assert digest(root / file) == value
    rows = []
    for key, fold in folds():
        arr = np.load(root / key / "predictions.npz")
        spec = json.loads((root / key / "config.json").read_text())
        y = outcomes(fold)
        methods = [k for k in arr.files if k not in ("x", "genes", "groups","dev_x","dev_y","train")
                   and not k.startswith("m_")]
        kept = "1"
        trace = []
        for k in map(str, range(1, 9)):
            changed = float(np.max(np.abs(arr[k] - arr[kept])))
            improve = spec[k]["dev"] < spec[kept]["dev"] - 1e-12
            if improve:
                kept = k
            trace.append(dict(round=int(k), accepted=bool(improve or k=="1"), incumbent=kept,
                              development_rmse=spec[k]["dev"], differs_from_incumbent=changed))
        np.testing.assert_allclose(arr[kept], arr["selected"])
        for group in sorted(set(arr["groups"])):
            mask = arr["groups"] == group
            scores = {method:error(arr[method][mask], y[mask]) for method in methods}
            rows.append(dict(key=key, group=str(group), scores=scores, selected=spec["selected"],
                             direct=spec["direct_sweep"], trace=trace))
    write(root.parent / "scores.json", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("freeze","score"))
    ap.add_argument("locked", type=Path)
    args = ap.parse_args()
    (freeze if args.action == "freeze" else score)(args.locked)
