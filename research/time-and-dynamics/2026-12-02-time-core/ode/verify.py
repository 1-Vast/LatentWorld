"""Replay the development decisions and strictly source-only held forecasts."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
import torch
from run import Arm, Dynamics, HERE, PANEL, SEEDS, dump, panels, sha


def score(array, observed, donor):
    error = np.linalg.norm(array.astype(float) - observed[None, :, 1:], axis=-1) / np.sqrt(
        observed.shape[-1]
    )
    grouped = np.stack([error[:, donor == d].mean(1) for d in sorted(set(donor))]).mean(0)
    return dict(one=grouped[0].tolist(), open=grouped[1].tolist(), mean=grouped.mean().item())


def solve_independently(cfg, state, source):
    """NumPy field, trained linear decoder and a high-accuracy adaptive DOP853 solver."""
    w = {k: v.detach().numpy().astype(float) for k, v in state.items()}
    x = source.astype(float)
    basis = w["basis"]
    h = w["hours"] / w["unit"]
    rates = np.logaddexp(0.0, w["lograte"])
    low = rates[:8] if cfg["diagonal"] else rates

    def field(t, flat):
        z = flat.reshape(-1, 8)
        dz = -z * low
        if cfg["network"]:
            outputs = []
            for i in range(2):
                inputs = z if cfg["network"] == "joint" else z[:, 4 * i : 4 * i + 4]
                if cfg["clock"]:
                    inputs = np.column_stack((inputs, np.full(len(z), t / w["times"][-1])))
                prefix = f"nets.{i}."
                hidden = np.tanh(inputs @ w[prefix + "0.weight"].T + w[prefix + "0.bias"])
                outputs.append(hidden @ w[prefix + "2.weight"].T + w[prefix + "2.bias"])
            dz = dz + np.concatenate(outputs, axis=1)
        if cfg["speed"]:
            dz = dz * np.exp(0.45 * np.tanh(z @ w["speed.weight"].T + w["speed.bias"]))
        return dz.ravel()

    out = []
    for k, interval in enumerate(h):
        initial = x - w["centers"][k]
        z = initial @ basis.T
        tail = initial - z @ basis
        t0 = w["times"][k].item()
        sol = solve_ivp(field, (t0, t0 + interval), z.ravel(), method="DOP853", rtol=1e-10, atol=1e-12)
        assert sol.success
        x = (
            w["centers"][k + 1]
            + sol.y[:, -1].reshape(-1, 8) @ basis
            + tail * np.exp(-interval * rates[-1])
        )
        out.append(x)
    return np.stack(out, 1)


def verify():
    frozen = json.loads((HERE / "frozen.json").read_bytes())
    held = json.loads((HERE / "held.json").read_bytes())
    assert sha(HERE / "frozen.json") == held["frozen_sha"]
    assert sha(HERE / "weights.pt") == frozen["weight_sha"] and sha(PANEL) == frozen["panel_sha"]
    assert sha(HERE / "PROTOCOL.md") == frozen["protocol_sha"]
    panels_now = panels()
    state = torch.load(HERE / "weights.pt", weights_only=True, map_location="cpu")
    pred = np.load(HERE / "predictions.npz")
    prior = HERE.parents[2] / "2026-12-02-core-integration/architecture"
    prior_abs = np.load(prior / "predictions.npz")
    prior_delta = np.load(prior / "sensitivity-predictions.npz")
    donors = {r: set() for r in ("train", "dev", "test")}
    result = dict(frozen_sha=sha(HERE / "frozen.json"), prior={}, integrator={}, panels={})
    selection = None
    for i, row in enumerate(frozen["rounds"], 1):
        assert i == row["i"]
        denominator = frozen["stage_mean_dev"]
        objective = np.mean(
            [m["mean"] / denominator[tag.split("_")[0]] for tag, m in row["details"].items()]
        )
        assert abs(objective - row["score"]) < 1e-12
        if selection is None or objective < frozen["rounds"][selection - 1]["score"]:
            selection = i
            assert row["accept"]
        else:
            assert not row["accept"]
        assert row["retained"] == selection
    assert selection == frozen["chosen"]
    max_score = max_source = max_dev = 0.0
    extra = Path(os.environ["LCW_MODEL_ARCHIVE"]) / "ode" if os.environ.get("LCW_MODEL_ARCHIVE") else None
    extra_count=0
    extra_diff=0.
    count = 0
    for name, p in panels_now.items():
        for role in donors:
            donors[role] |= set(p["donor"][p["split"] == role])
        masks = {r: p["split"] == r for r in donors}
        tr = p["x"][masks["train"]]
        v = p["x"][masks["dev"]]
        test = p["x"][masks["test"]]
        donor = p["donor"][masks["test"]]
        observed = pred[name + "_observed"]
        if extra:
            for alpha in (.1,1.,10.,100.,1000.):
                with np.load(extra/f"{name}-ridge-{alpha:g}.npz") as saved:
                    for mode in (0,1):
                        seq=[]
                        for j in range(v.shape[1]-1):
                            i=0 if mode else j
                            tag=f"{i}_{j+1}"
                            centered=v[:,i].numpy().astype(float)-saved["source_"+tag]
                            out=(centered/saved["scale_"+tag])@saved["coef_"+tag]+saved["target_"+tag]
                            seq.append(out)
                        extra_diff=max(extra_diff,float(abs(np.stack(seq,1)-saved["direct"][mode]).max()))
                extra_count+=1
        np.testing.assert_array_equal(test.numpy(), observed)
        np.testing.assert_array_equal(p["rows"][masks["test"]], prior_abs[name + "_rows"])
        np.testing.assert_array_equal(observed[:, 1:], prior_abs[name + "_target"])
        result["panels"][name] = {
            r: dict(histories=int(m.sum()), donors=len(set(p["donor"][m]))) for r, m in masks.items()
        }
        result["prior"][name] = {}
        for tag, arr in (
            (
                "previous_absolute",
                np.stack([prior_abs[f"{name}_{r}_direct_ridge"] for r in ("one", "open")]),
            ),
            (
                "previous_change",
                np.stack([prior_delta[f"{name}_direct_change_{r}"] for r in ("one", "open")]),
            ),
        ):
            result["prior"][name][tag] = score(arr, observed, donor)
        for tag, metric in held["scores"][name].items():
            fresh = score(pred[f"{name}_{tag}"], observed, donor)
            max_score = max(
                max_score,
                max(abs(np.array(fresh["one"]) - metric["one"])),
                max(abs(np.array(fresh["open"]) - metric["open"])),
                abs(fresh["mean"] - metric["mean"]),
            )
            count += 1
        for row in frozen["rounds"]:
            for seed in SEEDS:
                bench = f"{name}_{seed}"
                selected_state = state[f"r{row['i']}_{bench}"]
                model = Dynamics(Arm(**row["arm"]), tr, p["hours"])
                model.load_state_dict(selected_state)
                assert sum(v.numel() for v in model.parameters()) == row["details"][bench]["parameters"]
                np.testing.assert_allclose(
                    model.basis.numpy() @ model.basis.numpy().T, np.eye(8), atol=2e-6
                )
                with torch.no_grad():
                    forecast=model.forecast(v).numpy()
                    dv = score(forecast, v.numpy(), p["donor"][masks["dev"]])
                    if extra:
                        with np.load(extra/f"r{row['i']}-{name}-{seed}.npz") as stored:
                            extra_diff=max(extra_diff,float(abs(forecast-stored["development"]).max()))
                        extra_count+=1
                    max_dev = max(max_dev, abs(dv["mean"] - row["details"][bench]["mean"]))
                    # Only the initial RNA and known schedule enter this replay.
                    x = test[:, 0]
                    opened = []
                    for j in range(len(p["hours"])):
                        x = model.advance(x, torch.full((len(x),), j, dtype=torch.long))
                        opened.append(x.numpy())
                tag = f"r{row['i']}_{seed}"
                archived = pred[name + "_" + tag][1]
                max_source = max(max_source, np.max(abs(np.stack(opened, 1) - archived)).item())
                if row["i"] in {3, 4, 5, 8, 10, frozen["chosen"]}:
                    precise = solve_independently(row["arm"], selected_state, test[:, 0].numpy())
                    refined = pred[f"{name}_{tag}_refined"][1] if row["arm"]["network"] else archived
                    result["integrator"][f"{name}_{tag}"] = dict(
                        normal_max=float(abs(precise - archived).max()),
                        refined_max=float(abs(precise - refined).max()),
                        normal_rms=float(np.mean((precise - archived) ** 2) ** 0.5),
                        refined_rms=float(np.mean((precise - refined) ** 2) ** 0.5),
                    )
    assert not (
        donors["train"] & donors["dev"]
        or donors["train"] & donors["test"]
        or donors["dev"] & donors["test"]
    )
    assert len(state) == 40 and max_source < 1e-5 and max_score < 1e-7 and max_dev < 1e-7
    if extra:
        assert extra_count==50 and extra_diff<1e-5
        result.update(extra_artifacts_checked=extra_count,extra_artifact_max_difference=extra_diff)
    result.update(
        weight_sets=len(state),
        held_models_and_diagnostics=count,
        max_source_difference=max_source,
        max_metric_error=max_score,
        max_development_error=max_dev,
        global_donors={r: len(d) for r, d in donors.items()},
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.write:
        dump("verification.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("prior", "integrator", "panels")}))
