"""Develop and evaluate paired auxiliary supervision for the archived Cuomo models."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


MIX = [0., .125, .25, .5, 1.]
SEED = 20261203
ROUTES = {"open": ("weights.npz", 1), "direct": ("direct-weights.npz", 2),
          "direct_same": ("weights.npz", 2)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def standardize(x):
    return (x - x.mean(axis=-1, keepdims=True)) / np.maximum(x.std(axis=-1, keepdims=True), 1e-8)


def auxiliaries(files, genes):
    true, wrong, labels = [], [], []
    rng = np.random.default_rng(SEED)
    for file in files:
        with np.load(file, allow_pickle=False) as d:
            axis = {g: j for j, g in enumerate(d["genes"])}
            assert len(axis) == len(d["genes"]) and set(genes) <= axis.keys()
            assert np.array_equal(d["times"], [0, 24, 48, 72])
            n = len(d["groups"])
            assert n == len(set(d["groups"])) and n >= 4
            x = standardize(d["x"][:, :, [axis[g] for g in genes]].astype(float))
            labels.append(str(d["study"]))
        # Each domain has its own four stage means. Margins are identical after shuffling.
        x -= x.mean(axis=0)
        order = rng.permutation(n)
        shifts = rng.permutation(n)[:4]
        idx = np.stack([np.roll(order, k) for k in shifts], axis=1)
        assert all(len(set(row)) == 4 for row in idx)
        shuffled = x[idx, np.arange(4)]
        np.testing.assert_allclose(shuffled.mean(0), x.mean(0), atol=1e-12)
        true.append(x)
        wrong.append(shuffled)
    assert labels == ["GSE140244", "GSE197067"]
    return {"paired": np.concatenate(true), "permuted": np.concatenate(wrong)}


def correction(world, residual, h):
    from model import ridge
    stages = [world.encode(residual[:, s] + world.a["reference"][s], s)[0]
              for s in range(4)]
    base = world.a[f"map{h}"]
    source = np.concatenate(stages[:-h])
    error = np.concatenate([stages[s+h] - stages[s] @ base[s] for s in range(4-h)])
    return ridge(source, error, np.ones(len(source)), .15)


def predict(world, query, delta, alpha, h):
    from model import World
    changed = world.a.copy()
    changed[f"map{h}"] = world.a[f"map{h}"] + alpha * delta
    route = (24., 24.) if h == 1 else (48.,)
    return World(world.c, changed).rollout(query, world.a["genes"], route)[0][:, -1]


def score(pred, target, groups):
    rmse = np.sqrt(np.square(pred - target).mean(axis=1))
    by = {str(g): float(rmse[groups == g].mean()) for g in np.unique(groups)}
    return {"rmse": float(np.mean(list(by.values()))), "experiment": by}


def main(args):
    sys.path.insert(0, str(args.previous))
    from model import World
    paths = [args.panel, args.feature_panel, *args.aux, args.previous / "model.py",
             args.previous / "weights.npz", args.previous / "direct-weights.npz", Path(__file__)]
    hashes = {p.name: digest(p) for p in paths}
    args.out.mkdir(exist_ok=True, parents=True)
    learn = args.mode == "develop"
    freeze = args.out / "frozen.json"
    with np.load(args.panel) as panel, np.load(args.feature_panel) as source:
        ids, donors, split = [panel["Cuomo_" + k] for k in ("group", "donor", "split")]
        for key in (ids, donors):
            sets = [set(key[split == s]) for s in ("train", "dev", "test")]
            assert all(not (sets[a] & sets[b]) for a,b in ((0,1),(0,2),(1,2)))
        np.testing.assert_array_equal(panel["Cuomo_hours"], [24.,24.,24.])
        mask = split == ("dev" if learn else "test")
        rows = panel["Cuomo_rows"][mask]
        genes = source["genes"]
        x = panel["Cuomo_x"][mask].astype(float)
        np.testing.assert_allclose(standardize(source["cu_mean"][rows].astype(float)), x,
                                   atol=4e-6, rtol=1e-6)
        assert len(genes) == x.shape[-1] == 64
    query, target = np.concatenate([x[:,0], x[:,1]]), np.concatenate([x[:,2], x[:,3]])
    groups = np.tile(ids[mask], 2)
    assert len(set(groups)) == 3
    world_residuals = auxiliaries(args.aux, genes)
    predictions = {"source": query, "target": target, "groups": groups,
                   "donors": np.tile(donors[mask], 2), "rows": np.tile(rows, 2),
                   "origin": np.repeat([0,1], len(rows)), "genes": genes}
    results = {}
    if learn:
        choices = {}
    else:
        frozen = json.loads(freeze.read_text(encoding="utf8"))
        assert hashes == frozen["sha256"]
        choices = frozen["alpha"]
    for name, (weights, horizon) in ROUTES.items():
        world = World.load(args.previous / weights)
        np.testing.assert_array_equal(genes, world.a["genes"])
        if learn:
            choices[name] = {}
        results[name] = {}
        for pairing, r in world_residuals.items():
            delta = correction(world, r, horizon)
            if learn:
                grid = [score(predict(world, query, delta, a, horizon), target, groups) for a in MIX]
                choices[name][pairing] = MIX[int(np.argmin([v["rmse"] for v in grid]))]
                results[name][pairing] = grid
            else:
                options = {"zero": 0., pairing: choices[name][pairing]}
                if pairing == "permuted":
                    options["permuted_at_paired_alpha"] = choices[name]["paired"]
                for key, alpha in options.items():
                    pred = predict(world, query, delta, alpha, horizon)
                    predictions[f"{name}_{key}"] = pred
                    results[name][key] = score(pred, target, groups)
        if learn:
            assert results[name]["paired"][0] == results[name]["permuted"][0]
    if learn:
        output = {"sha256": hashes, "grid": MIX, "seed": SEED, "alpha": choices, "dev": results}
        path = freeze
    else:
        np.savez_compressed(args.out / "test-predictions.npz", **predictions)
        output = {"frozen_sha256": digest(freeze), "alpha": choices, "test": results}
        path = args.out / "test.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(path, choices)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["develop", "score"])
    for arg in ("previous", "panel", "feature-panel", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--aux", type=Path, nargs=2, required=True, metavar=("MEMORY", "UNSTIMULATED"))
    main(p.parse_args())
