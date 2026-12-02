"""Recompute every archived horizon score and replay native/compact checkpoints."""
import json
from pathlib import Path

import numpy as np
import torch
from compare import Arm, DIM, HERE, PANEL, Predictor, file_hash, panels, write
from src.world.compact import CompactPopulationPredictor


def verify_vector(pred, truth, groups, scores):
    out = []
    for group in np.unique(groups):
        ix = groups == group
        # Euclidean norms and explicit normalization independently reproduce the expression RMSE.
        errors = np.linalg.norm(pred[ix].astype(float) - truth[ix], axis=-1) / np.sqrt(truth.shape[-1])
        values = np.mean(errors, axis=0)
        np.testing.assert_allclose(scores["by_group"][str(group)], values, atol=2e-6, rtol=0)
        out.append(values)
    np.testing.assert_allclose(scores["per_horizon"], np.mean(out, axis=0), atol=2e-6, rtol=0)


def main():
    dev = json.loads((HERE / "development.json").read_text())
    test = json.loads((HERE / "test.json").read_text())
    extra = json.loads((HERE / "sensitivity.json").read_text())
    budget = json.loads((HERE / "budget-development.json").read_text())
    assert dev["panel"] == file_hash(PANEL) and dev["protocol"] == file_hash(HERE / "PROTOCOL.md")
    assert test["development"] == file_hash(HERE / "development.json")
    assert extra["dev"] == file_hash(HERE / "budget-development.json")
    assert all(
        int(v) == int(min(budget["scores"][i], key=budget["scores"][i].get))
        for i, v in budget["selected"].items()
    )
    best = float("inf")
    for i, r in enumerate(dev["rounds"], 1):
        assert r["i"] == i
        quality = np.mean([a["score"] for v in r["arrays"].values() for a in v.values()])
        assert abs(quality - r["dev"]) < 1e-10 and r["accept"] == (quality < best)
        if r["accept"]:
            best = quality
    pp = panels()
    genes = np.load(PANEL)["genes"].tolist()
    maximum = 0.0
    checked = 0
    checkpoints = 0
    with np.load(HERE / "predictions.npz") as a, np.load(HERE / "sensitivity-predictions.npz") as b:
        for name, d in pp.items():
            tr = d["split"] == "train"
            q = d["split"] == "test"
            y = d["x"][q, 1:].numpy()
            group = d["group"][q]
            for s in ("train", "dev", "test"):
                assert test["splits"][name][s] == d["rows"][d["split"] == s].tolist()
            np.testing.assert_array_equal(a[name + "_target"], y)
            np.testing.assert_array_equal(a[name + "_groups"], group)
            np.testing.assert_array_equal(a[name + "_rows"], d["rows"][q])
            for n, scores in test["scores"][name].items():
                if n == "references":
                    for key, m in scores.items():
                        verify_vector(a[name + "_" + key], y, group, m)
                        checked += 1
                    continue
                for seed, v in scores.items():
                    for k in ("open", "one"):
                        verify_vector(a[f"{name}_r{n}_{seed}_{k}"], y, group, v[k])
                        checked += 1
            for n, runs in extra["results"][name].items():
                if n == "public_comparator":
                    continue
                if n.startswith("direct_change_"):
                    verify_vector(b[name + "_" + n], y, group, runs)
                    checked += 1
                    continue
                for k, res in runs.items():
                    for mode in ("open", "one"):
                        verify_vector(b[f"{name}_{n}_{k}_{mode}"], y, group, res[mode])
                        checked += 1
                    if k == "extra_seed_71":
                        verify_vector(b[f"{name}_{n}_wrong_origin"], y, group, res["wrong_origin"])
                        checked += 1
            for seed in (19, 43):
                path = HERE / f"{name}-compact-{seed}.pt"
                assert (
                    file_hash(path)
                    == extra["results"][name]["public_comparator"][str(seed)]["checkpoint_sha256"]
                )
                model = CompactPopulationPredictor.load(path)
                replay = model.predict(d["x"][q, 0], d["hours"], feature_names=genes).numpy()
                maximum = max(maximum, float(np.max(np.abs(replay - a[f"{name}_r10_{seed}_open"]))))
                checkpoints += 1
            # Compare the public native rollout to the original direct calls to world.step.
            mdl = Predictor(Arm("native"), d["x"][tr])
            mdl.load_state_dict(torch.load(HERE / f"{name}-native-19.pt", weights_only=True))
            mdl.eval()
            x = d["x"][q, 0]
            cloud = mdl.cloud(x - mdl.center[0])
            with torch.no_grad():
                start = mdl.world.initial_state(cloud)
                batch = len(x)
                horizon = len(d["hours"])
                tokens = torch.zeros(horizon, batch, 1, 4)
                states = mdl.world.rollout(
                    start,
                    tokens,
                    tokens,
                    elapsed_hours=d["hours"][:, None].expand(-1, batch),
                    events=torch.zeros(horizon, batch, dtype=torch.long),
                )
                trajectory = torch.stack(
                    [mdl.center[j] + mdl.decoder(st["z"][:, 0]) for j, st in enumerate(states, 1)], 1
                ).numpy()
            maximum = max(maximum, float(np.max(np.abs(trajectory - a[name + "_r7_19_open"]))))
            checkpoints += 1
    assert maximum < 2e-4
    summary = dict(
        ten_development_decisions=True,
        heldout_prediction_arrays=checked,
        checkpoint_replays=checkpoints,
        max_replay_coordinate_difference=maximum,
        source=file_hash(PANEL),
    )
    print(summary)


if __name__ == "__main__":
    main()
