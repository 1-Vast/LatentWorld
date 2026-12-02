"""Independent budget selection, source interventions and public comparator replay."""
import argparse
import json
import sys
import numpy as np
import torch
from compare import HERE, PANEL, STEPS, SEEDS, Arm, panels, file_hash, fit, metrics, ridge, write
from src.world.compact import CompactPopulationPredictor

ROUNDS = (1, 2, 3, 7, 10)
BUDGETS = {100: 0.003, 300: 0.001, 600: 0.001}


def budget(stage):
    dev = json.loads((HERE / "development.json").read_text())
    pp = panels()
    if stage == "develop":
        costs = {}
        selected = {}
        for n in ROUNDS:
            arm = Arm(**dev["rounds"][n - 1]["candidate"])
            scores = {100: dev["rounds"][n - 1]["dev"]}
            for steps in (300, 600):
                scores[steps] = float(
                    np.mean(
                        [
                            fit(ds, arm, seed, "dev", steps=steps, lr=BUDGETS[steps])[0]["score"]
                            for ds in pp.values()
                            for seed in SEEDS
                        ]
                    )
                )
            selected[n] = min(scores, key=scores.get)
            costs[n] = scores
            print("budget", n, scores, selected[n], flush=True)
            write(
                "budget-development.json",
                dict(dev=file_hash(HERE / "development.json"), selected=selected, scores=costs),
            )
        return
    selected = json.loads((HERE / "budget-development.json").read_text())["selected"]
    assert len(selected) == len(ROUNDS)
    results = {}
    arrays = {}
    genes = np.load(PANEL)["genes"].tolist()
    for name, d in pp.items():
        results[name] = {}
        tr = d["split"] == "train"
        te = d["split"] == "test"
        grp = d["group"][te]
        truth = d["x"][te, 1:].numpy()
        for n in ROUNDS:
            arm = Arm(**dev["rounds"][n - 1]["candidate"])
            runs = {}
            for spec, steps, rate, phase, seeds in [
                ("budget", selected[str(n)], BUDGETS[selected[str(n)]], True, SEEDS),
                ("extra_seed", 100, 0.003, True, (71,)),
                ("no_phase", 100, 0.003, False, SEEDS if n != 2 else ()),
            ]:
                for seed in seeds:
                    score, pred, model = fit(
                        d, arm, seed, "test", steps=steps, lr=rate, phase_means=phase, return_model=True
                    )
                    if spec == "extra_seed":
                        x = d["x"][te].clone()
                        with torch.no_grad():
                            x[:, 1:] = 123456.0
                            check = model.paths(x, d["hours"])[1]
                            assert torch.equal(check, torch.from_numpy(pred["open"]))
                            x[:, 0] = torch.roll(x[:, 0], 1, 0)
                            shuffled = model.paths(x, d["hours"])[1].numpy()
                        score["wrong_origin"] = metrics(shuffled, truth, grp)
                        arrays[name + f"_{n}_wrong_origin"] = shuffled
                    for key, p in pred.items():
                        arrays[f"{name}_{n}_{spec}_{seed}_{key}"] = p
                    runs[f"{spec}_{seed}"] = score
            results[name][str(n)] = runs
        native = Arm(**dev["rounds"][6]["candidate"])
        _, _, fitted = fit(d, native, 19, "test", return_model=True)
        torch.save(fitted.state_dict(), HERE / f"{name}-native-19.pt")
        # Train the published low-rank module from scratch and test its actual checkpoint entry point.
        with np.load(HERE / "predictions.npz") as primary:
            core = {}
            for seed in SEEDS:
                public = CompactPopulationPredictor.fit(
                    d["x"][tr], d["hours"], rank=16, seed=seed, feature_names=genes
                )
                path = HERE / f"{name}-compact-{seed}.pt"
                public.save(path)
                loaded = CompactPopulationPredictor.load(path)
                score = loaded.predict(d["x"][te, 0], d["hours"], feature_names=genes).numpy()
                diff = float(np.max(np.abs(score - primary[f"{name}_r10_{seed}_open"])))
                assert diff < 2e-4, (name, seed, diff)
                one = np.stack(
                    [
                        loaded.predict(d["x"][te, j], d["hours"][j : j + 1], start_stage=j)[:, 0].numpy()
                        for j in range(d["x"].shape[1] - 1)
                    ],
                    1,
                )
                difference = float(np.max(np.abs(one - primary[f"{name}_r10_{seed}_one"])))
                assert difference < 2e-4
                core[seed] = dict(
                    checkpoint_sha256=file_hash(path), max_open_delta=diff, max_one_delta=difference
                )
            results[name]["public_comparator"] = core
        # Strong direct reference retains the entire source RNA and estimates only its change.
        train = d["x"][tr].numpy().astype(float)
        query = d["x"][te].numpy().astype(float)
        import hashlib

        folds = np.array(
            [int.from_bytes(hashlib.sha256(k.encode()).digest()[:2], "big") % 3 for k in d["donor"][tr]]
        )
        for mode in ("one", "open"):
            horizon = []
            for j in range(train.shape[1] - 1):
                src = j if mode == "one" else 0
                x, y = train[:, src], train[:, j + 1] - train[:, src]

                def risk(lam):
                    return np.mean(
                        [
                            np.mean(
                                (ridge(x[folds != k], y[folds != k], x[folds == k], lam) - y[folds == k])
                                ** 2
                            )
                            for k in np.unique(folds)
                        ]
                    )

                lam = min((0.03, 0.3, 3.0, 30.0), key=risk)
                horizon.append(query[:, src] + ridge(x, y, query[:, src], lam))
            pred = np.stack(horizon, axis=1)
            results[name]["direct_change_" + mode] = metrics(pred, truth, grp)
            arrays[name + "_direct_change_" + mode] = pred.astype(np.float32)
        print("sensitivity", name, "done", flush=True)
    write("sensitivity.json", dict(dev=file_hash(HERE / "budget-development.json"), results=results))
    np.savez_compressed(HERE / "sensitivity-predictions.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "test"))
    budget(parser.parse_args().stage)
