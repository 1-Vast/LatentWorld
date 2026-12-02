"""Measured group RNA forecasts with a two-block neural ODE."""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.func import jvp
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1] / "2026-12-01-server-rollout/dynamics"))
from run import direct, edges, fixed_baselines, grouped_scores, phase_condition, rollout, split_panel
from successor import PCASuccessor, condition_design


SEEDS = (7, 29)
BASE_NAMES = ("persistence", "stage_mean", "mean_displacement", "rna_ridge", "direct_ridge",
              "direct_krr", "pca_complement")
MODES = {"M1": "joint", "M3_independent": "independent",
         "M3_first_receives": "first", "M3_second_receives": "second"}
RIDGES = (.1, 1., 10.)


@dataclass(frozen=True)
class Settings:
    coupling: str = "joint"
    direction: bool = False
    multistep: bool = False
    complement: bool = False
    balanced: bool = False
    noise: float = 0.
    cap: float = .5
    linear: bool = False
    internal_time: bool = False
    days: bool = False
    rotate: bool = False
    decoder: bool = False


BATCHES = (
    {"I1": {"multistep": True}, "I2": {"complement": True}, "I3": {"balanced": True},
     "I4": {"noise": .15}, "I5": {"cap": .15}},
    {"I6": {"linear": True}, "I7": {"internal_time": True}, "I8": {"days": True},
     "I9": {"rotate": True}, "I10": {"decoder": True}},
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def coordinates(history, rotate):
    source, _, _ = edges(history)
    center = source.mean(0)
    basis = np.linalg.svd(source - center, full_matrices=False)[2][:16].T
    if rotate:
        displacement = np.diff(history, axis=1).mean(0) @ basis
        _, _, right = np.linalg.svd(displacement, full_matrices=True)
        basis = basis @ right.T
    return center, basis


class Field(nn.Module):
    def __init__(self, train, durations, settings):
        super().__init__()
        center, basis = coordinates(train, settings.rotate)
        means = np.diff(train, axis=1).mean(0)
        z = (train - center) @ basis
        zscale = z[:, :-1].reshape(-1, basis.shape[1]).std(0).clip(min=.05)
        mean_z = means @ basis
        residual_scale = (np.diff(z, axis=1) - mean_z).reshape(-1, basis.shape[1]).std(0).clip(min=.01)
        complement = means - mean_z @ basis.T
        block = basis.shape[1] // 2
        mask = np.ones((2, basis.shape[1]))
        if settings.coupling in ("independent", "second"):
            mask[0, block:] = 0.
        if settings.coupling in ("independent", "first"):
            mask[1, :block] = 0.
        stages = len(durations)
        buffers = dict(center=center, basis=basis, periods=durations, phase=np.eye(stages),
                       mean_z=mean_z, mean_complement=complement, zscale=zscale,
                       phase_z=z[:, :-1].mean(0), field_scale=residual_scale, mask=mask)
        for name, values in buffers.items():
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.float32))
        self.settings = settings
        input_width = basis.shape[1] + stages + 1
        self.networks = nn.ModuleList(
            nn.Linear(input_width, block) if settings.linear else
            nn.Sequential(nn.Linear(input_width, 24), nn.Tanh(), nn.Linear(24, block))
            for _ in range(2))
        for network in self.networks:
            layer = network if settings.linear else network[-1]
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if settings.decoder:
            self.decoder_weight = nn.Parameter(torch.zeros(basis.shape[1], basis.shape[0]))

    def encode(self, state):
        return (state - self.center) @ self.basis

    def velocity(self, z, time, stage):
        centered = (z - self.phase_z[stage]) / self.zscale
        phase = self.phase[stage]
        time_feature = time / self.periods[stage, None]
        if not self.settings.internal_time:
            time_feature = torch.zeros_like(time_feature)
        inputs = [torch.cat((centered * mask, phase, time_feature), dim=-1) for mask in self.mask.unbind()]
        residual = torch.cat([net(x) for net, x in zip(self.networks, inputs, strict=True)], dim=-1)
        drift = self.mean_z[stage] / self.periods[stage, None]
        return drift + self.settings.cap * self.field_scale * residual.tanh()

    def decode(self, z, time, stage):
        state = z @ self.basis.T
        if self.settings.complement:
            state = state + time / self.periods[stage, None] * self.mean_complement[stage]
        if self.settings.decoder:
            residual = (z / self.zscale).tanh() @ self.decoder_weight
            state = state + residual - (residual @ self.basis) @ self.basis.T
        return state

    def observed_velocity(self, z, time, stage):
        velocity = self.velocity(z, time, stage)
        return jvp(lambda q, t: self.decode(q, t, stage),
                   (z, time), (velocity, torch.ones_like(time)))[1]

    def step(self, state, stage, substeps=2, jitter=None):
        z = self.encode(state)
        if jitter is not None:
            z = z + jitter * self.zscale
        start = z
        delta = self.periods[stage, None] / substeps
        time = torch.zeros_like(delta)
        for _ in range(substeps):
            k1 = self.velocity(z, time, stage)
            k2 = self.velocity(z + delta*k1/2, time + delta/2, stage)
            k3 = self.velocity(z + delta*k2/2, time + delta/2, stage)
            k4 = self.velocity(z + delta*k3, time + delta, stage)
            z = z + delta*(k1 + 2*k2 + 2*k3 + k4)/6
            time = time + delta
        return state + self.decode(z, time, stage) - self.decode(start, torch.zeros_like(time), stage)


def model_periods(dataset, steps, settings):
    if settings.days and dataset == "Jerber":
        return np.array([19., 22.]) / 20.5
    return np.ones(steps)


def model_rollout(model, initial, steps, substeps=2, restart=None):
    state = initial
    chain = []
    for index in range(steps):
        if restart is not None:
            state = restart[:, index]
        phase = torch.full((len(state),), index, dtype=torch.long, device=state.device)
        state = model.step(state, phase, substeps)
        chain.append(state)
    return torch.stack(chain, dim=1)


def fit_model(history, dataset, settings, seed, epochs, device):
    torch.manual_seed(seed)
    start = perf_counter()
    train = torch.as_tensor(history, dtype=torch.float32, device=device)
    rows, stages, genes = train.shape
    steps = stages - 1
    initial = train[:, :-1].reshape(-1, genes)
    target = train[:, 1:].reshape(-1, genes)
    phase = torch.arange(steps, device=device).repeat(rows)
    model = Field(history, model_periods(dataset, steps, settings), settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.012, weight_decay=.001)
    delta = target - initial
    train_scale = delta.square().mean().clamp_min(1e-8)
    proxy = delta / model.periods[phase, None]
    proxy_norm = torch.linalg.vector_norm(proxy, dim=1)
    proxy_norm_scale = proxy_norm.square().mean().clamp_min(1e-8)
    generator = torch.Generator(device=device).manual_seed(seed + 440)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        noise = None
        if settings.noise:
            noise = torch.randn((len(initial), len(model.zscale)), generator=generator, device=device)
            noise = noise * settings.noise
        measured_prediction = model.step(initial, phase, jitter=noise)
        error = measured_prediction - target
        loss = error.square().mean() / train_scale
        if settings.balanced:
            standardized = (error @ model.basis) / model.zscale
            loss = loss + .5 * standardized.square().mean()
        if settings.direction:
            decoded = model.observed_velocity(model.encode(initial),
                                              torch.zeros((len(initial), 1), device=device), phase)
            norms = torch.linalg.vector_norm(decoded, dim=1)
            angle = 1 - F.cosine_similarity(decoded, proxy, dim=1, eps=1e-8)
            magnitude = (norms - proxy_norm).square().mean() / proxy_norm_scale
            loss = loss + .1 * (angle.mean() + magnitude)
        if settings.multistep:
            open_loop = model_rollout(model, train[:, 0], steps)
            loss = .5 * (loss + (open_loop - train[:, 1:]).square().mean() / train_scale)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Nonfinite loss for {dataset} {settings} seed {seed}")
    return model.eval(), {"seed": seed, "loss": float(loss.detach()), "seconds": perf_counter()-start}


@torch.no_grad()
def predict(models, initial, steps, substeps=2, restart=None):
    device = models[0].basis.device
    state = torch.as_tensor(initial, dtype=torch.float32, device=device)
    measured = None if restart is None else torch.as_tensor(restart, dtype=torch.float32, device=device)
    predictions = [model_rollout(model, state, steps, substeps, measured) for model in models]
    return torch.stack(predictions).mean(0).cpu().numpy()


@torch.no_grad()
def velocity_check(model, measured):
    model = model.to(dtype=torch.float64)
    device = model.basis.device
    source = torch.as_tensor(measured[:, :-1].copy(), dtype=torch.float64, device=device)
    target = torch.as_tensor(measured[:, 1:].copy(), dtype=torch.float64, device=device)
    phase = torch.arange(source.shape[1], device=device).expand(source.shape[:2])
    time = torch.zeros_like(phase[..., None], dtype=source.dtype)
    z = model.encode(source)
    dz = model.velocity(z, time, phase)
    computed = model.observed_velocity(z, time, phase)
    eps = 1e-5
    finite = (model.decode(z + eps*dz, time + eps, phase)
              - model.decode(z - eps*dz, time - eps, phase)) / (2*eps)
    torch.testing.assert_close(computed, finite, atol=2e-8, rtol=2e-7)
    proxy = (target - source) / model.periods[phase, None]
    cosine = F.cosine_similarity(computed, proxy, dim=-1)
    return {"jvp_finite_difference_max_abs": float((computed-finite).abs().max()),
            "proxy_cosine_by_step": cosine.mean(0).cpu().tolist(),
            "observed_velocity_rmse_by_step": ((computed-proxy).square().mean((0, 2)).sqrt().cpu().tolist())}


def measures(predicted, target, group):
    by_group = grouped_scores(predicted, target, group)
    macro = np.mean(list(by_group.values()), axis=0)
    return {"by_group": by_group, "by_step": macro.tolist(), "mean": float(macro.mean())}


def baseline(name, strength, history, initial):
    steps = history.shape[1] - 1
    if name in ("direct_ridge", "direct_krr"):
        return direct(history, initial, strength, name == "direct_krr")
    if name == "pca_complement":
        source, target, condition = edges(history)
        model = PCASuccessor.fit(source, target, condition, rank=16, ridge=1., shrink=.5)
        mean = np.diff(history, axis=1).mean(0)
        complement = mean - (mean @ model.basis) @ model.basis.T

        def successor(values, phase):
            return model.step(values, phase_condition(len(values), steps, phase)) + complement[phase]

        return rollout(successor, initial, steps)
    return rollout(fixed_baselines(history, strength)[name], initial, steps)


def loaded_panels(args):
    return {name: split_panel(getattr(args, name.lower()), name) for name in ("Cuomo", "Jerber")}


def fingerprints(args):
    return {"panels": {name: digest(getattr(args, name)) for name in ("cuomo", "jerber")},
            "code": {p.name: digest(p) for p in
                     (Path(__file__), Path(sys.modules["run"].__file__), Path(sys.modules["successor"].__file__))}}


def develop(args, panels, device):
    records, baseline_records = {}, {}
    for name, panel in panels.items():
        history, unit, _, grouping, fit, dev, _ = panel
        groups = grouping[dev] if name == "Cuomo" else unit[dev]
        cohort = history[dev]
        baseline_records[name] = {}
        for base in BASE_NAMES:
            penalties = RIDGES if base in ("direct_ridge", "direct_krr", "rna_ridge") else (1.,)
            metrics = []
            for ridge in penalties:
                estimate = baseline(base, ridge, history[fit], cohort[:, 0])
                metrics.append({"ridge": ridge, **measures(estimate, cohort[:, 1:], groups)})
            baseline_records[name][base] = min(metrics, key=lambda row: row["mean"])

    def evaluate(label, settings, parent=None):
        record = {"settings": asdict(settings), "parent": parent, "datasets": {}}
        for name, panel in panels.items():
            history, unit, _, grouping, fit, dev, _ = panel
            cohort = history[dev]
            groups = grouping[dev] if name == "Cuomo" else unit[dev]
            fitted = [fit_model(history[fit], name, settings, seed, args.epochs, device) for seed in SEEDS]
            models = [model for model, _ in fitted]
            estimated = predict(models, cohort[:, 0], cohort.shape[1]-1)
            result = measures(estimated, cohort[:, 1:], groups)
            result["training"] = [trace for _, trace in fitted]
            if label in ("M1", "M4"):
                refined = predict(models, cohort[:, 0], cohort.shape[1]-1, substeps=8)
                result["rk4_max_abs_2_vs_8"] = float(np.abs(refined - estimated).max())
                result["velocity"] = velocity_check(models[0], cohort)
            record["datasets"][name] = result
        records[label] = record
        print(json.dumps({"development": label, "rmse": {k: v["by_step"] for k, v in record["datasets"].items()}},
                         allow_nan=False), flush=True)

    for label, coupling in MODES.items():
        evaluate(label, Settings(coupling=coupling))
    evaluate("M4", Settings(direction=True))

    def rank(label):
        return np.mean([result["mean"] / records["M1"]["datasets"][name]["mean"]
                        for name, result in records[label]["datasets"].items()])

    parent = min(records, key=rank)
    chosen = [parent]
    for batch in BATCHES:
        for label, change in batch.items():
            evaluate(label, replace(Settings(**records[parent]["settings"]), **change), parent)
        parent = min((parent, *batch), key=rank)
        chosen.append(parent)
        dump(args.out / "development_progress.json", {"candidates": records, "selected": chosen})
        print(json.dumps({"selected": chosen, "normalized_development_rmse": rank(parent)}), flush=True)
    output = {"fingerprints": fingerprints(args), "epochs": args.epochs, "seeds": SEEDS,
              "selection_path": chosen, "candidates": records, "baseline_selection": baseline_records,
              "selected": parent}
    dump(args.out / "development.json", output)
    return output


def final_score(args, panels, device, development):
    assert development["fingerprints"] == fingerprints(args)
    assert development["epochs"] == args.epochs and development["seeds"] == list(SEEDS)
    results, arrays = {}, {}
    selected = development["selected"]
    for name, panel in panels.items():
        history, unit, genes, _, fit, dev, test = panel
        train = history[fit | dev]
        initial, group = history[test, 0], unit[test]
        steps = history.shape[1] - 1
        outputs, optimization = {}, {}
        for label, record in development["baseline_selection"][name].items():
            outputs[label] = baseline(label, record["ridge"], train, initial)
        model_names = tuple(dict.fromkeys((*MODES, "M4", selected)))
        for label in model_names:
            settings = Settings(**development["candidates"][label]["settings"])
            fitted = [fit_model(train, name, settings, seed, args.epochs, device) for seed in SEEDS]
            models = [model for model, _ in fitted]
            outputs[label] = predict(models, initial, steps)
            optimization[label] = [record for _, record in fitted]
            if label != selected:
                continue
            # These controls are computed after the open-loop forecast.
            measured = history[test].copy()
            swap = np.arange(len(initial))
            for cohort in np.unique(group):
                rows = np.flatnonzero(group == cohort)
                swap[rows] = np.roll(rows, 1)
            outputs["mismatched_initial"] = predict(models, initial[swap], steps)
            outputs["mean_initial"] = predict(models, np.broadcast_to(train[:, 0].mean(0), initial.shape).copy(), steps)
            outputs["observed_restart"] = predict(models, initial, steps, restart=measured[:, :-1])
            outputs["selected_rk4_8"] = predict(models, initial, steps, substeps=8)
            np.testing.assert_array_equal(outputs[label][:, 0], outputs["observed_restart"][:, 0])
            diagnostics = velocity_check(models[0], measured)
            diagnostics["rk4_max_abs_2_vs_8"] = float(np.abs(outputs["selected_rk4_8"] - outputs[label]).max())
        truth = history[test, 1:]
        results[name] = {"scores": {key: measures(value, truth, group) for key, value in outputs.items()},
                         "optimization": optimization, "diagnostics": diagnostics,
                         "train_rows": np.flatnonzero(fit | dev).tolist(), "test_rows": np.flatnonzero(test).tolist()}
        arrays.update({f"{name}_{key}": value for key, value in
                       dict(actual=truth, initial=initial, genes=genes, group=group,
                            test_rows=np.flatnonzero(test), **outputs).items()})
    archive = args.out / "predictions.npz"
    np.savez_compressed(archive, **arrays)
    receipt = {"fingerprints": fingerprints(args), "development_sha256": digest(args.out / "development.json"),
               "prediction_sha256": digest(archive), "selected": selected, "device": str(device),
               "epochs": args.epochs, "datasets": results}
    dump(args.out / "scores.json", receipt)
    verify(args.out / "scores.json")
    print(json.dumps({"final_selected": selected, "datasets": {
        name: {key: record["by_step"] for key, record in details["scores"].items()}
        for name, details in results.items()}}, allow_nan=False), flush=True)


def verify(path):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    archive = path.parent / "predictions.npz"
    assert digest(archive) == receipt["prediction_sha256"]
    assert digest(path.parent / "development.json") == receipt["development_sha256"]
    with np.load(archive, allow_pickle=False) as data:
        for name, recorded in receipt["datasets"].items():
            group, target = data[f"{name}_group"], data[f"{name}_actual"]
            for label, row in recorded["scores"].items():
                result = measures(data[f"{name}_{label}"], target, group)
                for cohort, values in result["by_group"].items():
                    np.testing.assert_allclose(values, row["by_group"][cohort], atol=1e-12, rtol=0)
                np.testing.assert_allclose(result["by_step"], row["by_step"], atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cuomo", "jerber", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--stage", choices=("develop", "score", "all"), default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}", flush=True)
        return
    if not all((args.cuomo, args.jerber, args.out)) or args.epochs < 1:
        parser.error("supply --cuomo, --jerber, --out and positive --epochs")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    panels = loaded_panels(args)
    if args.stage in ("develop", "all"):
        develop(args, panels, device)
    if args.stage in ("score", "all"):
        development = json.loads((args.out / "development.json").read_text(encoding="utf-8"))
        final_score(args, panels, device, development)


if __name__ == "__main__":
    main()
