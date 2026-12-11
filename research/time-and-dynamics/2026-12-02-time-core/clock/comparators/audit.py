"""Retest production comparators on the exact raw-unit temporal benchmark."""
import argparse
import json
import os
from pathlib import Path
import sys
from dataclasses import replace
import hashlib

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as clock

sys.path.insert(0, str(HERE.parents[4]))
from src.world.compact import CompactPopulationPredictor
from src.world.physical_time import PhysicalTimeTransition

DOMAINS = ("Cuomo", "Jerber")
SEEDS = (19, 43)
ALPHA = sorted(set([10.0**i for i in range(-5, 5)] + [0.03, 0.3, 3.0, 30.0]))
GAINS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
torch.set_num_threads(1)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def external_json_matches(path, digest):
    # Parent receipts were acquired with Windows line endings. Ordinary Git
    # checkouts may use LF; require identical content apart from this conversion.
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return digest in {hashlib.sha256(content).hexdigest() for content in (lf, lf.replace(b"\n", b"\r\n"))}


def dump(name, v):
    (HERE / name).write_bytes((json.dumps(v, indent=2, allow_nan=False) + "\n").encode())


def extra_path(filename):
    base = os.environ.get("LCW_MODEL_ARCHIVE")
    if base:
        path = Path(base) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    return None


def prepare(train, tg, weighted):
    w = np.ones(len(train))
    if weighted:
        _, idx, count = np.unique(tg, return_inverse=True, return_counts=True)
        w = 1.0 / count[idx]
    w *= len(w) / w.sum()
    means = np.average(train, axis=0, weights=w)
    deviation = train - means
    scale = np.sqrt(np.average(deviation**2, axis=0, weights=w)).clip(0.05)
    return w, means, deviation, scale


def affine_grid(train, tg, x, t, weighted, archive_name=None):
    w, means, dev, scale = prepare(train, tg, weighted)
    sw = np.sqrt(w)
    out = {}
    floors = {}
    near = {}
    cache = {}
    saved = dict(histories=train, groups=tg, times=t, weights=w, means=means, scale=scale,
                 penalties=ALPHA, gains=GAINS) if archive_name else {}
    for i, j in clock.pairs(t):
        q = x[:, i] - means[i]
        u = dev[:, i]
        v = dev[:, j]
        if i not in cache:
            design = u / scale[i] / np.sqrt(train.shape[-1])
            qm = q / scale[i] / np.sqrt(train.shape[-1])
            eig, vec = np.linalg.eigh((design * sw[:, None]) @ (design * sw[:, None]).T)
            cache[i] = (eig.clip(0), vec, qm @ (design * sw[:, None]).T @ vec)
        eig, vec, proj = cache[i]
        # Fit corrections against the training-time source and destination means.
        level = vec.T @ (v * sw[:, None])
        init = vec.T @ (u * sw[:, None])
        if archive_name:
            saved[f"eigenvalues_{i}"] = eig
            saved[f"projection_{i}"] = (u / scale[i] / np.sqrt(train.shape[-1]) * sw[:, None]).T @ vec
            saved[f"response_{i}_{j}"] = level
            saved[f"source_{i}"] = init
        for gain in GAINS:
            anchor = means[j] + gain * q
            floors.setdefault(gain, []).append(anchor)
            for alpha in ALPHA:
                corr = (proj / (eig + alpha)) @ (level - gain * init)
                out.setdefault((gain, alpha, weighted), []).append(anchor + corr)
        if not weighted:
            order = np.argsort(cdist(q / scale[i], u / scale[i]), axis=1)
            for k in (1, 3, 5, 10, 0):
                relevant = order[:, : k if k else len(train)]
                for gain in (0.0, 1.0):
                    y = train[relevant, j].mean(1) + gain * (x[:, i] - train[relevant, i].mean(1))
                    near.setdefault((k, gain), []).append(y)
    if archive_name:
        np.savez_compressed(archive_name, **saved)
    stack = lambda d: {k: np.stack(v, 1) for k, v in d.items()}
    return stack(out), stack(floors), stack(near)


def compact_predictions(model, x, t, genes):
    return clock.predict(
        x,
        t,
        lambda q, i, j: model.predict(q, np.diff(t[i : j + 1]), start_stage=int(i), feature_names=genes)[
            :, -1
        ].numpy(),
    )


def develop():
    domains = {}
    for name in DOMAINS:
        tr, tg, x, g, t, genes = clock.dataset(name, "dev")
        metrics = {}
        compact = []
        for seed in SEEDS:
            for steps in (50, 100, 300, 600):
                model = CompactPopulationPredictor.fit(
                    tr, np.diff(t), feature_names=genes.tolist(), rank=16, steps=steps, seed=seed
                )
                y = compact_predictions(model, x, t, genes)
                checkpoint = extra_path(f"compact/{name}-{seed}-{steps}.pt")
                if checkpoint:
                    model.save(checkpoint)
                    np.savez_compressed(checkpoint.with_suffix(".npz"), development=y)
                s = clock.scores(y, x, t, g)["macro"]
                compact.append(dict(seed=seed, steps=steps, dev=s))
        best = min(
            (50, 100, 300, 600), key=lambda k: np.mean([r["dev"] for r in compact if r["steps"] == k])
        )
        for seed in SEEDS:
            model = CompactPopulationPredictor.fit(
                tr, np.diff(t), feature_names=genes.tolist(), rank=16, steps=best, seed=seed
            )
            model.save(HERE / f"{name}-{seed}.pt")
        grid = {}
        floors = {}
        near = {}
        for weighted in (False, True):
            a, b, c = affine_grid(tr, tg, x, t, weighted, extra_path(f"ridge/{name}-{int(weighted)}.npz"))
            grid.update({k: clock.scores(v, x, t, g)["macro"] for k, v in a.items()})
            if not weighted:
                floors = {k: clock.scores(v, x, t, g)["macro"] for k, v in b.items()}
                near = {k: clock.scores(v, x, t, g)["macro"] for k, v in c.items()}
        family = {
            "level": [k for k in grid if k[0] == 0 and not k[2]],
            "delta": [k for k in grid if k[0] == 1 and not k[2]],
            "matched": list(grid),
        }
        for label, keys in family.items():
            v = min(keys, key=grid.get)
            metrics[label] = dict(key=v, dev=grid[v])
        for label, values in (("floor", floors), ("neighbor", near)):
            v = min(values, key=values.get)
            metrics[label] = dict(key=v, dev=values[v])
        grid_file = extra_path(f"ridge/{name}-development.json")
        if grid_file:
            grid_file.write_text(json.dumps({
                "ridge": [{"gain": k[0], "penalty": k[1], "group_weight": k[2], "dev": v}
                         for k, v in grid.items()],
                "floor": [{"gain": k, "dev": v} for k,v in floors.items()],
                "neighbor": [{"k": k[0], "gain": k[1], "dev": v} for k,v in near.items()]
            }, indent=2),encoding="utf8")
        domains[name] = dict(
            compact_budget=best,
            compact=compact,
            selected=metrics,
            candidate_counts={
                **{k: len(v) for k, v in family.items()},
                "floor": len(floors),
                "neighbor": len(near),
            },
        )
        print(name, "budget", best, "selected", metrics, flush=True)
    dump(
        "frozen.json",
        dict(
            domains=domains,
            protocol_sha=sha(HERE / "PROTOCOL.md"),
            parent_development_sha=sha(HERE.parent / "development.json"),
            data_sha=sha(clock.DATA),
            splits_sha=sha(clock.SPLITS),
        ),
    )


def physical_labels(name, role):
    original = np.load(clock.DATA)
    rows = json.loads(clock.SPLITS.read_bytes())["splits"][name][role]
    return (
        (original["cu_experiment"][rows], original["cu_donor"][rows])
        if name == "Cuomo"
        else (original["je_unit"][rows], original["je_donor"][rows])
    )


def rotate(groups):
    out = np.arange(len(groups))
    for key in np.unique(groups):
        ix = np.flatnonzero(groups == key)
        out[ix] = np.roll(ix, 1)
    return out


def swaps(perm, block, donor):
    return dict(
        rows=len(block),
        moved=int(sum(perm != np.arange(len(perm)))),
        other_block=int(sum(block != block[perm])),
        other_donor=int(sum(donor != donor[perm])),
    )


def physical_forecasts(model, x, t, genes, name, perm):
    def infer(q, i):
        return model.initial_state(q, condition_id=name, feature_names=genes, start_hours=t[i])

    data = {k: [] for k in ("production", "swap_origin_matched", "swap_z", "reencode", "swap_change")}
    for i, j in clock.pairs(t):
        root = infer(x[:, i], i)
        data["production"].append(model.rollout(root, np.diff(t[i : j + 1]))[0][:, -1])
        wrong = infer(x[perm, i], i)
        data["swap_origin_matched"].append(model.rollout(wrong, np.diff(t[i : j + 1]))[0][:, -1])
        if j == i + 1:
            for k in ("swap_z", "reencode", "swap_change"):
                data[k].append(data["production"][-1])
            continue
        mid = model.step(root, t[i + 1] - t[i])
        swapped = replace(mid, coordinates=mid.coordinates[perm])
        data["swap_z"].append(model.rollout(swapped, np.diff(t[i + 1 : j + 1]))[0][:, -1])
        diff = model.readout(mid) - x[:, i]
        for label, step in (("reencode", diff), ("swap_change", diff[perm])):
            restored = infer(x[:, i] + step, i + 1)
            data[label].append(model.rollout(restored, np.diff(t[i + 1 : j + 1]))[0][:, -1])
    return {k: np.stack(v, 1) for k, v in data.items()}


def held():
    frozen = json.loads((HERE / "frozen.json").read_bytes())
    assert frozen["protocol_sha"] == sha(HERE / "PROTOCOL.md")
    assert external_json_matches(HERE.parent / "development.json", frozen["parent_development_sha"])
    assert frozen["data_sha"] == sha(clock.DATA) and external_json_matches(clock.SPLITS,frozen["splits_sha"])
    original = np.load(HERE.parent / "predictions.npz")
    ledger = {}
    arrays = {}
    audit = {}
    for name in DOMAINS:
        tr, tg, x, g, t, genes = clock.dataset(name, "test")
        params = frozen["domains"][name]
        models = {}
        for seed in SEEDS:
            m = CompactPopulationPredictor.load(HERE / f"{name}-{seed}.pt")
            models[f"compact_{seed}"] = compact_predictions(m, x, t, genes)
        grid = {}
        floors = {}
        near = {}
        for weighted in (False, True):
            a, b, c = affine_grid(tr, tg, x, t, weighted)
            grid.update(a)
            if not weighted:
                floors, near = b, c
        for label, rec in params["selected"].items():
            key = rec["key"]
            models[label] = (
                floors[key]
                if label == "floor"
                else near[tuple(key)]
                if label == "neighbor"
                else grid[tuple(key)]
            )
        models["fixed_mean_direction"] = floors[1.0]
        for key in (
            "chosen",
            "prior",
            "level",
            "delta",
            "persistence",
            "stage_mean",
            "swap_origin",
            "broken_history",
        ):
            models["parent_" + key] = original[f"{name}_{key}"]
        # Raw expression, weighted stage means and the default rank of the actual deployment.
        physical = PhysicalTimeTransition.fit(
            tr, t, feature_names=genes.tolist(), condition_id=name, group_ids=tg
        )
        checkpoint = extra_path(f"physical/{name}.pt")
        if checkpoint:
            physical.save(checkpoint)
        block, donor = physical_labels(name, "test")
        train_block, train_donor = physical_labels(name, "train")
        matched = rotate(block)
        models.update(physical_forecasts(physical, x, t, genes, name, matched))
        maxdiff = np.max(np.abs(models["production"] - models["parent_chosen"])).item()
        rng = np.random.default_rng(707)
        broken = [swaps(rng.permutation(len(tr)), train_block, train_donor) for _ in t[1:]]
        audit[name] = dict(
            parent_test_roll=swaps(np.roll(np.arange(len(x)), 1), block, donor),
            same_block_test_roll=swaps(matched, block, donor),
            broken_train=broken,
            production_research_difference=maxdiff,
        )
        ledger[name] = {k: clock.scores(v, x, t, g) for k, v in models.items()}
        arrays.update({name + "_" + k: v for k, v in models.items()})
        print(name, {k: round(v["macro"], 6) for k, v in ledger[name].items()}, audit[name], flush=True)
    np.savez_compressed(HERE / "predictions.npz", **arrays)
    dump("results.json", dict(frozen_sha=sha(HERE / "frozen.json"), metrics=ledger, diagnostics=audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "held"))
    args = parser.parse_args()
    (develop if args.stage == "develop" else held)()
