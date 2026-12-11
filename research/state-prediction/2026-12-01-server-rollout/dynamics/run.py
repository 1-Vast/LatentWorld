"""Fit and score fixed experiments on measured population RNA trajectories."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from successor import PCASuccessor, ridge_shared


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
BASELINES = ("persistence", "stage_mean", "mean_displacement", "direct_ridge", "direct_krr", "rna_ridge")
DYNAMICS = ("pca_ridge", "pca_shrink", "neural", "neural_direction", "multistep", "multistep_direction")
RIDGES = (.1, 1., 10.)
SHRINKS = (.25, .5, 1.)
SEEDS = (7, 29, 97)


def split_panel(path, dataset):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    history, unit = data["mean"], data["unit"]
    counts = data["cells" if dataset == "Cuomo" else "counts"]
    complete = np.isfinite(history).all(axis=(1, 2)) & (counts >= 10).all(1)
    if dataset == "Cuomo":
        eligible = complete & (data["split"] == "train")
        test = complete & (data["split"] == "test")
        grouping = data["experiment"]
        eligible_groups = sorted(set(grouping[eligible]), key=lambda k: sha256(k.encode()).digest())
        validation = eligible & np.isin(grouping, eligible_groups[:3])
    else:
        test = complete & (unit == "pool1")
        grouping = data["donor"]
        eligible = complete & (unit == "pool10") & ~np.isin(grouping, grouping[test])
        validation = eligible & np.array([sha256(k.encode()).digest()[0] < 52 for k in grouping])
        assert not set(grouping[eligible]) & set(grouping[test])
    fit = eligible & ~validation
    assert not np.any(eligible & test)
    assert fit.any() and validation.any() and test.any()
    return history, unit, data["gene"], grouping, fit, validation, test


def edges(history):
    size, stages, genes = history.shape
    source = history[:, :-1].reshape(-1, genes)
    target = history[:, 1:].reshape(-1, genes)
    phase = np.tile(np.eye(stages - 1), (size, 1))
    return source, target, phase


def fixed_baselines(history, ridge):
    mean = history.mean(0)
    source, target, phase = edges(history)
    _, displacement, slope = ridge_shared(source, target - source, phase, ridge)
    phase_source = history[:, :-1].mean(0)
    base = {
        "persistence": lambda current, step: current,
        "stage_mean": lambda current, step: np.broadcast_to(mean[step + 1], current.shape),
        "mean_displacement": lambda current, step: current + mean[step + 1] - mean[step],
        "rna_ridge": lambda current, step: current + displacement[step] + (current - phase_source[step]) @ slope,
    }
    return base


def sqdistance(x, y):
    return np.maximum((x*x).sum(1)[:, None] + (y*y).sum(1) - 2 * x @ y.T, 0)


def direct(history, initial, ridge, kernel):
    source = history[:, 0] - history[:, 0].mean(0)
    query = initial - history[:, 0].mean(0)
    if kernel:
        distances = sqdistance(source, source)
        off_diagonal = distances[~np.eye(len(source), dtype=bool)]
        bandwidth = np.median(off_diagonal)
        gram = np.exp(-distances / max(bandwidth, 1e-10))
        cross = np.exp(-sqdistance(query, source) / max(bandwidth, 1e-10))
        column = gram.mean(0)
        cross = cross - cross.mean(1, keepdims=True) - column + column.mean()
        gram = gram - column[:, None] - column + column.mean()
    else:
        gram, cross = source @ source.T, query @ source.T
    target = history[:, 1:].reshape(len(history), -1)
    center = target.mean(0)
    dual = np.linalg.solve(gram + ridge*np.eye(len(gram)), target - center)
    return (center + cross @ dual).reshape(-1, history.shape[1]-1, history.shape[2])


def phase_condition(size, steps, phase):
    return np.broadcast_to(np.eye(steps)[phase], (size, steps))


def linear_step(history, ridge, shrink):
    source, target, phase = edges(history)
    model = PCASuccessor.fit(source, target, phase, ridge=ridge, shrink=shrink)

    def step(current, index):
        return model.step(current, phase_condition(len(current), history.shape[1]-1, index))

    return model, step


class ResidualSuccessor(nn.Module):
    def __init__(self, base, phases):
        super().__init__()
        for name in ("center", "basis", "mean_source", "mean_delta", "slope"):
            self.register_buffer(name, torch.as_tensor(getattr(base, name), dtype=torch.float32))
        self.register_buffer("phase", torch.eye(phases))
        latent = base.basis.shape[1]
        self.net = nn.Sequential(nn.Linear(latent + phases, 64), nn.SiLU(), nn.Linear(64, latent))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.shrink = base.shrink

    def forward(self, source, phase, residual_scale=1.):
        condition = self.phase[phase]
        design = torch.cat((torch.ones_like(condition[..., :1]), condition), dim=-1)
        latent = (source - self.center) @ self.basis
        deviations = latent - design @ self.mean_source
        common = design @ self.mean_delta + self.shrink * deviations @ self.slope
        correction = self.net(torch.cat((deviations, condition), dim=-1))
        return source + (common + residual_scale * correction) @ self.basis.T


def fit_net(history, base, seed, multistep, use_direction, device, epochs):
    torch.manual_seed(seed)
    observed = torch.as_tensor(history, dtype=torch.float32, device=device)
    model = ResidualSuccessor(base, history.shape[1]-1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.015, weight_decay=.001)
    change = observed[:, 1:] - observed[:, :-1]
    actual_norm = torch.linalg.vector_norm(change, dim=-1)
    nonzero = actual_norm > 1e-8
    scale = change.square().mean().clamp_min(1e-8)
    norm_scale = actual_norm.square().mean().clamp_min(1e-8)
    phase = torch.arange(change.shape[1], device=device).expand(change.shape[:2])
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(observed[:, :-1], phase)
        loss = (prediction - observed[:, 1:]).square().mean() / scale
        if use_direction:
            difference = prediction - observed[:, :-1]
            predicted_norm = torch.linalg.vector_norm(difference, dim=-1)
            cosine = F.cosine_similarity(difference, change, dim=-1, eps=1e-8)
            angular = ((1 - cosine) * nonzero).sum() / nonzero.sum().clamp_min(1)
            radial = (predicted_norm - actual_norm).square().mean() / norm_scale
            loss = loss + .1 * angular + .1 * radial
        if multistep:
            current = observed[:, 0]
            path = []
            for index in range(change.shape[1]):
                current = model(current, phase[:, index])
                path.append(current)
            rollout_error = (torch.stack(path, dim=1) - observed[:, 1:]).square().mean() / scale
            loss = .5 * (loss + rollout_error)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise RuntimeError(f"nonfinite training loss for seed {seed}")
    return model.eval(), float(loss.detach())


def network_step(models, device, residual_scale):
    @torch.inference_mode()
    def step(current, index):
        encoded = torch.as_tensor(current, dtype=torch.float32, device=device)
        phase = torch.full((len(current),), index, dtype=torch.long, device=device)
        return torch.stack([model(encoded, phase, residual_scale) for model in models]).mean(0).cpu().numpy()

    return step


def rollout(step, initial, steps, restart=None):
    current = initial
    path = []
    for index in range(steps):
        if restart is not None:
            current = restart[:, index]
        current = step(current, index)
        path.append(current)
    return np.stack(path, axis=1)


def grouped_scores(prediction, target, groups):
    rmse = np.sqrt(np.square(prediction - target).mean(-1))
    return {str(group): rmse[groups == group].mean(0).tolist() for group in np.unique(groups)}


def opening_metric(prediction, validation, groups):
    return float(np.mean(list(grouped_scores(prediction, validation[:, 1:], groups).values())))


def evaluate(dataset, panel, out, device, epochs, transferred_family=None):
    history, unit, genes, grouping, fit, validation, testing = split_panel(panel, dataset)
    training, development = history[fit], history[validation]
    dev_groups = grouping[validation] if dataset == "Cuomo" else unit[validation]
    steps = history.shape[1] - 1
    config = defaultdict(list)
    losses = {}

    def register(name, settings, prediction):
        record = {"parameters": settings, "validation_rmse": opening_metric(prediction, development, dev_groups)}
        config[name].append(record)

    dev_initial = development[:, 0]
    for strength in RIDGES:
        fixed = fixed_baselines(training, strength)
        for name, step in fixed.items():
            if strength == RIDGES[0] or name == "rna_ridge":
                register(name, {"ridge": strength}, rollout(step, dev_initial, steps))
        for kernel, name in ((False, "direct_ridge"), (True, "direct_krr")):
            register(name, {"ridge": strength}, direct(training, dev_initial, strength, kernel))
        for shrink in SHRINKS:
            _, step = linear_step(training, strength, shrink)
            prediction = rollout(step, dev_initial, steps)
            register("pca_shrink", {"ridge": strength, "shrink": shrink}, prediction)
            if shrink == 1:
                register("pca_ridge", {"ridge": strength, "shrink": shrink}, prediction)

    chosen = lambda name: min(config[name], key=lambda record: record["validation_rmse"])
    pca_params = chosen("pca_shrink")["parameters"]
    for name in DYNAMICS[2:]:
        base, _ = linear_step(training, **pca_params)
        fitted = [fit_net(training, base, seed, name.startswith("multistep"), name.endswith("direction"),
                          device, epochs) for seed in SEEDS]
        losses[f"validation_{name}"] = [loss for _, loss in fitted]
        models = [model for model, _ in fitted]
        for shrink in SHRINKS:
            step = network_step(models, device, shrink)
            register(name, {**pca_params, "residual_scale": shrink}, rollout(step, dev_initial, steps))

    best_dynamics = min(DYNAMICS, key=lambda name: chosen(name)["validation_rmse"])
    best_baseline = min(BASELINES, key=lambda name: chosen(name)["validation_rmse"])
    candidates = BASELINES + DYNAMICS
    selected = {name: chosen(name) for name in candidates}
    train, test = history[fit | validation], history[testing]
    groups, initial = unit[testing], test[:, 0]
    if transferred_family is not None:
        diagnostic_model = transferred_family
    else:
        diagnostic_model = best_dynamics

    predictions, successors = {}, {}
    for name in candidates:
        params = selected[name]["parameters"]
        if name in ("direct_ridge", "direct_krr"):
            predictions[name] = direct(train, initial, params["ridge"], name == "direct_krr")
            continue
        if name in BASELINES:
            step = fixed_baselines(train, params["ridge"])[name]
        else:
            base, step = linear_step(train, params["ridge"], params["shrink"])
            if name in DYNAMICS[2:]:
                fitted = [fit_net(train, base, seed, name.startswith("multistep"), name.endswith("direction"),
                                  device, epochs) for seed in SEEDS]
                losses[f"refit_{name}"] = [loss for _, loss in fitted]
                step = network_step([model for model, _ in fitted], device, params["residual_scale"])
        predictions[name] = rollout(step, initial, steps)
        successors[name] = step

    best_step = successors[diagnostic_model]
    swapped = np.arange(len(initial))
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        swapped[members] = np.roll(members, 1)
    assert np.all(swapped != np.arange(len(swapped)))
    predictions["observed_restart"] = rollout(best_step, initial, steps, test[:, :-1])
    predictions["within_group_mismatched_start"] = rollout(best_step, initial[swapped], steps)
    no_source = np.broadcast_to(train[:, :-1].mean(0), test[:, :-1].shape).copy()
    predictions["no_individual_source"] = rollout(best_step, initial, steps, no_source)
    for name, prediction in predictions.items():
        if prediction.shape != test[:, 1:].shape or not np.isfinite(prediction).all():
            raise RuntimeError(f"invalid predictions for {dataset} {name}")
    np.testing.assert_allclose(predictions[diagnostic_model][:, 0], predictions["observed_restart"][:, 0])

    archive = out / f"{dataset.lower()}_predictions.npz"
    np.savez_compressed(archive, initial=initial, measured=test[:, 1:], genes=genes,
                        history_rows=np.flatnonzero(testing), group=groups,
                        mismatched_rows=np.flatnonzero(testing)[swapped], **predictions)
    scores = {name: grouped_scores(prediction, test[:, 1:], groups) for name, prediction in predictions.items()}
    result = {
        "dataset": dataset, "input_sha256": sha256(panel.read_bytes()).hexdigest(),
        "prediction_file": archive.name, "prediction_sha256": sha256(archive.read_bytes()).hexdigest(),
        "fit_rows": np.flatnonzero(fit).tolist(), "validation_rows": np.flatnonzero(validation).tolist(),
        "test_rows": np.flatnonzero(testing).tolist(), "epochs": epochs, "seeds": SEEDS, "device": str(device),
        "validation_matrix": dict(config), "selected": selected, "best_dynamics": best_dynamics,
        "best_baseline": best_baseline, "diagnostic_model": diagnostic_model, "losses": losses,
        "scores": scores, "macro_rmse": {name: np.mean(list(grouped.values()), axis=0).tolist()
                                         for name, grouped in scores.items()},
    }
    receipt = out / f"{dataset.lower()}_scores.json"
    result["code_sha256"] = {name: sha256((HERE / name).read_bytes()).hexdigest()
                             for name in ("run.py", "successor.py")}
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    verify(receipt)
    print(json.dumps({"dataset": dataset, "fit": int(fit.sum()), "validation": int(validation.sum()),
                      "test": int(testing.sum()), "best_dynamics": best_dynamics, "best_baseline": best_baseline,
                      "diagnostic_model": diagnostic_model, "macro_rmse": result["macro_rmse"]},
                     ensure_ascii=False), flush=True)
    return best_dynamics


def verify(receipt):
    result = json.loads(receipt.read_text(encoding="utf-8"))
    path = receipt.parent / result["prediction_file"]
    assert sha256(path.read_bytes()).hexdigest() == result["prediction_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["history_rows"], result["test_rows"])
        for name, scores in result["scores"].items():
            recalculated = grouped_scores(archive[name], archive["measured"], archive["group"])
            assert recalculated == scores, name
            assert np.mean(list(recalculated.values()), axis=0).tolist() == result["macro_rmse"][name], name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuomo", type=Path, default=RESEARCH / "v5/causal_queries/cuomo_means.npz")
    parser.add_argument("--jerber", type=Path, default=RESEARCH / "v5/r6_iterations/future/jerber_means.npz")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--verify", type=Path, nargs="+")
    args = parser.parse_args()
    if args.verify:
        for path in args.verify:
            verify(path)
            print(f"Verified {path}", flush=True)
        return
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    selected = evaluate("Cuomo", args.cuomo, args.out, device, args.epochs)
    evaluate("Jerber", args.jerber, args.out, device, args.epochs, selected)


if __name__ == "__main__":
    main()
