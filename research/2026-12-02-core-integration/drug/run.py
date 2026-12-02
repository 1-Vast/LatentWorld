"""Production endpoint transfer and calibration on measured, held-out same-drug cohorts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.world.data import Archive
from src.world.training import TrainConfig, fit_endpoint, load_experiment
from src.world.trajectory import advance, fit_transition, load_stepper

PARENT = HERE.parent / "production/artifacts/base.pt"
WELLS = HERE / "wells.npz"
CHAINS = HERE / "chains.npz"
MODELS = ("inherit", "reset", "freeze")
SEEDS = (19, 43)
torch.set_num_threads(1)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def rmse(pred, y, drug):
    errors = np.sqrt(np.mean((pred - y) ** 2, axis=1, dtype=float))
    individual = {str(k): float(np.mean(errors[drug == k])) for k in np.unique(drug)}
    return dict(by_drug=individual, macro=float(np.mean(list(individual.values()))))


def build_chains():
    d = Archive(WELLS, "endpoint").data
    old = np.load(HERE.parents[1] / "2026-12-02-staged-world/drug/panel.npz")
    original = np.load(HERE / "raw-indices.npz")["old_rows"]
    labels = old["labels"][original]
    pairmap = {"plate10": "plate50", "plate9": "plate49", "plate33": "plate51", "plate34": "plate52"}

    def key(i):
        return tuple(labels[i, [0, 1, 2, 3, 4, 5]])

    lookup = {}
    for i in range(len(labels)):
        k = key(i)
        lookup.setdefault(k, []).append(i)
    pairs = []
    for i, row in enumerate(labels):
        if row[0] != "A549" or row[3] != "24.0" or row[2] not in pairmap:
            continue
        target = tuple([row[0], row[1], pairmap[row[2]], "72.0", row[4], row[5]])
        if target not in lookup:
            continue
        assert len(lookup[target]) == 1 and len(lookup[key(i)]) == 1
        j = lookup[target][0]
        assert d["split"][i] == d["split"][j] and d["condition_id"][i] == d["condition_id"][j]
        pairs.append((i, j))
    pairs = np.asarray(pairs)
    left, right = pairs.T
    order = pairs.reshape(-1)
    data = {
        k: v[order].copy() if v.ndim and len(v) == len(labels) else v.copy()
        for k, v in d.items()
        if k not in ("source_id", "source_sample_id", "group_id", "control_id")
    }
    for keyname in ("source_id", "source_sample_id"):
        dest = keyname.replace("source", "target")
        data[keyname] = np.column_stack([d[keyname][left], d[dest][left]]).reshape(-1)
    for keyname in ("x", "valid", "observed"):
        data["source_" + keyname][1::2] = d["target_" + keyname][left]
    data.update(
        group_id=np.repeat(d["group_id"][left], 2),
        control_id=np.repeat(d["source_sample_id"][left], 2),
        event=np.tile([1, 2], len(pairs)),
        elapsed_hours=np.tile([24.0, 48.0], len(pairs)).astype("f4"),
        trajectory_id=np.repeat(np.char.add("path/", d["target_id"][left]), 2),
        step_index=np.tile([0, 1], len(pairs)),
    )
    np.savez_compressed(CHAINS, **data)
    a = Archive(CHAINS, "endpoint")
    assert set(a.splits) == {"train", "val", "test"} and len(a.trajectories) == len(pairs)
    np.savez_compressed(HERE / "chain-index.npz", pairs=pairs)
    print(
        "chains", [(s, int((d["split"][left] == s).sum())) for s in ("train", "val", "test")], flush=True
    )


def cfg(seed, stage):
    return TrainConfig(
        steps=72 if stage == "A" else 24,
        batch=8 if stage == "A" else 3,
        cap=10,
        lr=0.001 if stage == "A" else 0.0005,
        eval_every=24 if stage == "A" else 8,
        flow_steps=3,
        seed=seed,
        device="cpu",
    )


def train(stage):
    for seed in SEEDS:
        for arm in MODELS:
            p = HERE / f"a-{seed}-{arm}.pt"
            if stage == "A":
                history = fit_endpoint(WELLS, PARENT, p, cfg(seed, stage), transfer=arm)
            else:
                history = fit_transition(
                    CHAINS, p, HERE / f"b-{seed}-{arm}.pt", cfg(seed, stage), horizon=2
                )
            print(stage, seed, arm, history[-1]["step"], flush=True)


def design(start, d, rows, elapsed):
    fp = d["action_fp_x"][rows]
    dose = np.log1p(d["intensity"][rows])[:, None]
    t = np.broadcast_to(elapsed, len(rows)).reshape(-1, 1) / 72
    return np.column_stack([start, fp, dose, t, dose * t, fp * dose, fp * t])


def direct(x, y, src, drugs, split, query, origin, residual):
    tr, va = split == "train", split == "val"
    scaler = StandardScaler().fit(x[tr])
    offset = src if residual else np.zeros_like(src)
    preds = {}
    for alpha in (1.0, 30.0, 300.0, 3000.0):
        model = Ridge(alpha=alpha, solver="cholesky").fit(scaler.transform(x[tr]), (y - offset)[tr])
        p = offset[va] + model.predict(scaler.transform(x[va]))
        preds[alpha] = (rmse(p, y[va], drugs[va])["macro"], model)
    chosen = min(preds, key=lambda k: preds[k][0])
    baseline = origin if residual else np.zeros_like(origin)
    return baseline + preds[chosen][1].predict(scaler.transform(query)), chosen


def to_raw(state, model, stats):
    return stats.inverse(model.world.decode(state["z"])).mean(1)


def evaluate():
    wa, ca = Archive(WELLS, "endpoint"), Archive(CHAINS, "endpoint")
    d = wa.data
    tr, va, te = (wa.indices(k) for k in ("train", "val", "test"))
    pairs = np.load(HERE / "chain-index.npz")["pairs"]
    l, r = pairs.T
    seq = d["split"][l]
    q = seq == "test"
    le, ri = l[q], r[q]
    x = d["source_x"].mean(1)
    y = d["target_x"].mean(1)
    drug = d["condition_id"]
    scores = {"A": {}, "B": {}}
    arrays = {
        "A_target": y[te],
        "B_target": y[ri],
        "A_keys": drug[te],
        "B_keys": drug[ri],
        "A_well_rows": te,
        "B_well_rows": pairs[q],
    }
    opts = {}

    def store(section, key, p):
        if torch.is_tensor(p):
            p = p.detach().numpy()
        arrays[section + "_" + key] = p
        scores[section][key] = rmse(p, arrays[section + "_target"], arrays[section + "_keys"])

    store("A", "vehicle", x[te])
    store("A", "train_average_delta", x[te] + (y[tr] - x[tr]).mean(0))
    store("B", "vehicle24", x[le])
    store("B", "observed24", y[le])
    feat = design(x, d, np.arange(wa.n), d["elapsed_hours"])
    seq_feat = design(x[l], d, l, 72)
    for residual in (False, True):
        tag = "delta" if residual else "absolute"
        for section, query, origin in (("A", feat[te], x[te]), ("B", seq_feat[q], x[le])):
            p, alpha = direct(feat, y, x, drug, d["split"], query, origin, residual)
            key = "endpoint_ridge_" + tag
            store(section, key, p)
            opts[section + "_" + key] = alpha
        p, alpha = direct(seq_feat, y[r], x[l], drug[l], seq, seq_feat[q], x[le], residual)
        store("B", "path_ridge_" + tag, p)
        opts["path_" + tag] = alpha
    drift = {}
    for seed in SEEDS:
        for arm in MODELS:
            p = HERE / f"a-{seed}-{arm}.pt"
            m, payload, stats = load_experiment(p, "cpu")
            init = torch.load(PARENT, map_location="cpu", weights_only=True)["base_initial_state"]
            saved = payload["world_state"]
            baseline = torch.load(PARENT, map_location="cpu", weights_only=True)["world_state"]
            drift[f"{arm}_{seed}"] = {
                k: float((saved["transition." + k] - baseline["transition." + k]).abs().max())
                for k in init
            }
            with torch.no_grad():
                pieces = {k: [] for k in ("native_generated", "latent_readout", "anchored_readout")}
                for start in range(0, len(te), 24):
                    rows = te[start : start + 24]
                    batch = wa.batch(rows, stats, "cpu")
                    rng = torch.Generator().manual_seed(300 + start)
                    noise = torch.randn(len(rows), 32, m.world.config.latent, generator=rng)
                    yhat = m(batch["source"], batch["condition"], n=32, steps=3, noise=noise)[
                        "expression"
                    ]
                    initial = m.world.initial_state(batch["source"])
                    final = advance(m, initial, batch, wa.source_kind)
                    readout = to_raw(final, m, stats)
                    pieces["native_generated"].append(stats.inverse(yhat).mean(1))
                    pieces["latent_readout"].append(readout)
                    pieces["anchored_readout"].append(
                        torch.from_numpy(x[rows]) + readout - to_raw(initial, m, stats)
                    )
                for key, rows in pieces.items():
                    store("A", f"{arm}_{seed}_{key}", torch.cat(rows))
            for training in ("A", "B"):
                path = p if training == "A" else HERE / f"b-{seed}-{arm}.pt"
                m, _, stats = load_stepper(path)
                with torch.no_grad():
                    first = wa.batch(le, stats, "cpu")
                    initial = m.world.initial_state(first["source"])
                    begin = advance(m, initial, first, "contemporaneous_control")
                    endbatch = wa.batch(ri, stats, "cpu")
                    endbatch["source"]["event"] = torch.full_like(endbatch["source"]["event"], 2)
                    endbatch["source"]["elapsed_hours"] = torch.full_like(
                        endbatch["source"]["elapsed_hours"], 48
                    )
                    final = advance(m, begin, endbatch, "pretreatment")
                    measured = m.world.initial_state(first["target"])
                    restart = advance(m, measured, endbatch, "pretreatment")
                    one = wa.batch(le, stats, "cpu")
                    one["source"]["elapsed_hours"] = torch.full_like(one["source"]["elapsed_hours"], 72)
                    direct_end = advance(m, initial, one, "contemporaneous_control")
                    # Reference predictions use only the same known source and plan; restart uses the observed middle.
                    for key, z, ref, anchor in [
                        ("open", final, initial, x[le]),
                        ("direct72", direct_end, initial, x[le]),
                        ("restart", restart, measured, y[le]),
                    ]:
                        output = to_raw(z, m, stats)
                        label = f"{training}_{arm}_{seed}_{key}"
                        store("B", label, output)
                        store(
                            "B",
                            label + "_anchored",
                            torch.from_numpy(anchor) + output - to_raw(ref, m, stats),
                        )
    np.savez_compressed(HERE / "predictions.npz", **arrays)
    counts = {
        k: dict(
            wells=int(sum(d["split"] == k)),
            drugs=len(set(drug[d["split"] == k])),
            vehicles=len(set(d["source_id"][d["split"] == k])),
            paths=int(sum(seq == k)),
            path_drugs=len(set(drug[l[seq == k]])),
        )
        for k in ("train", "val", "test")
    }
    write(
        "scores.json",
        dict(
            inputs={p.name: digest(p) for p in (WELLS, CHAINS, PARENT)},
            counts=counts,
            by_drug=scores,
            alphas=opts,
            base_controlled_weight_difference=drift,
            checkpoints={p.name: digest(p) for p in sorted(HERE.glob("*.pt"))},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "A", "B", "score"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        build_chains()
    elif stage == "score":
        evaluate()
    else:
        train(stage)
