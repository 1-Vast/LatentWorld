"""Extend the frozen LW-STATE-006 representation training and evaluator."""

import argparse
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot


def modules(dimension, width, phases):
    encoder = nn.Sequential(nn.Linear(16, width), nn.Tanh(), nn.Linear(width, dimension))
    return encoder, nn.Linear(dimension, 16), nn.Linear(dimension + phases, 16)


def losses(models, inputs, targets, phase, arm):
    encoder, decoder, reader = models
    state = encoder(inputs)
    reconstruction = (decoder(state) - inputs).square().mean()
    response = (reader(torch.cat([state, phase], 1)) - targets).square().mean()
    return reconstruction, response, reconstruction + (0 if arm == "reconstruction" else response)


def preflight(device):
    torch.manual_seed(186)
    inputs = torch.randn(20, 16, dtype=torch.float64, device=device)
    phase = one_hot(torch.arange(len(inputs), device=device) % 2).double()
    # A known rank-three response with a phase-dependent translation, plus identity reconstruction.
    left = torch.randn(16, 3, dtype=torch.float64, device=device) / 4
    right = torch.randn(3, 16, dtype=torch.float64, device=device) / 4
    shift = torch.randn(2, 16, dtype=torch.float64, device=device) / 4
    targets = inputs @ left @ right + phase @ shift
    models = tuple(model.to(device=device, dtype=torch.float64) for model in modules(32, 24, 2))
    parameters = [param for model in models for param in model.parameters()]
    before = losses(models, inputs, targets, phase, "response")[2]
    before.backward()
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in parameters)
    assert all(float(param.grad.norm()) > 0 for param in parameters)
    weight = models[0][0].weight
    analytic = float(weight.grad[0, 0])
    epsilon = 1e-6
    with torch.no_grad():
        original = weight[0, 0].clone()
        weight[0, 0] = original + epsilon
        plus = float(losses(models, inputs, targets, phase, "response")[2])
        weight[0, 0] = original - epsilon
        minus = float(losses(models, inputs, targets, phase, "response")[2])
        weight[0, 0] = original
    finite_difference = (plus - minus) / (2 * epsilon)
    np.testing.assert_allclose(analytic, finite_difference, rtol=1e-4, atol=1e-8)
    optimizer = torch.optim.Adam(parameters, lr=0.01)
    for _ in range(1000):
        optimizer.zero_grad()
        losses(models, inputs, targets, phase, "response")[2].backward()
        optimizer.step()
    with torch.no_grad():
        reconstruction, response, total = losses(models, inputs, targets, phase, "response")
        wrong = losses(models, inputs.roll(2, dims=0), targets, phase, "response")[1]
    assert float(total) < 0.01 * float(before.detach())
    assert float(wrong) > 30 * float(response)
    return {
        "synthetic_fit_rows": len(inputs),
        "synthetic_response_rank": 3,
        "gradient_analytic": analytic,
        "gradient_finite_difference": finite_difference,
        "initial_total_mse": float(before.detach()),
        "fit_reconstruction_mse": float(reconstruction),
        "fit_response_mse": float(response),
        "fit_response_input_permutation_mse": float(wrong),
    }


def train_snapshots(x, y, phase, seed, budget, device, journal):
    rng = np.random.default_rng(seed)
    wrong = np.arange(len(x))
    for phase_id in np.unique(phase):
        order = rng.permutation(np.flatnonzero(phase == phase_id))
        wrong[order] = np.roll(order, 1)
    assert np.any(wrong != np.arange(len(x)))
    inputs = torch.as_tensor(x, dtype=torch.float32, device=device)
    targets = torch.as_tensor(y, dtype=torch.float32, device=device)
    phase_tokens = one_hot(torch.tensor(phase, device=device)).float()
    checkpoints = budget["steps"]

    for arm, dimension, width in budget["arms"]:
        torch.manual_seed(seed)
        models = modules(dimension, width, phase_tokens.shape[1])
        models = tuple(model.to(device) for model in models)
        encoder = models[0]
        parameters = [param for model in models for param in model.parameters()]
        active = models[:2] if arm == "reconstruction" else models
        optimizer = torch.optim.Adam(
            parameters, lr=budget["learning_rate"], fused=device.type == "cuda"
        )
        target = targets[wrong] if arm == "shuffled" else targets
        elapsed = 0.0
        start = time.monotonic()
        for step in range(1, max(checkpoints) + 1):
            optimizer.zero_grad()
            reconstruction, response, total = losses(models, inputs, target, phase_tokens, arm)
            total.backward()
            optimizer.step()
            if step not in checkpoints:
                continue
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.monotonic() - start
            gradient_norms = {
                name: float(torch.linalg.vector_norm(torch.stack([
                    param.grad.norm() for param in model.parameters()
                ])))
                for name, model in zip(("encoder", "decoder", "reader"), active)
            }
            assert all(np.isfinite(norm) for norm in gradient_norms.values())
            with torch.no_grad():
                hidden = encoder[:2](inputs)
                state = encoder[2](hidden)
                state_cpu = state.cpu().numpy().astype(np.float64)
                spectrum = np.linalg.svd(state_cpu - state_cpu.mean(0), compute_uv=False)
                actual_response = losses(models, inputs, targets, phase_tokens, arm)[1]
            tag = f"{arm}_d{dimension}_w{width}_u{step}"
            record = {
                "seed": seed,
                "arm": arm,
                "tag": tag,
                "state_dimension": dimension,
                "encoder_width": width,
                "population_tokens": 1,
                "population_input_dimension": inputs.shape[1],
                "updates": step,
                "batch_rows": len(inputs),
                "effective_batch_rows": len(inputs),
                "training_row_exposures": step * len(inputs),
                "per_row_exposures": step,
                "changed_labels": int(np.sum(wrong != np.arange(len(x)))) if arm == "shuffled" else 0,
                "optimizer": "Adam",
                "fused": device.type == "cuda",
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gradient_norms": gradient_norms,
                "objective_pre_update": float(total.detach()),
                "reconstruction_mse": float(reconstruction.detach()),
                "assigned_response_mse": float(response.detach()),
                "true_response_mse_post_update": float(actual_response),
                "parameters": sum(param.numel() for param in parameters),
                "active_parameters": sum(param.numel() for model in active for param in model.parameters()),
                "state_singular_values": spectrum.tolist(),
                "state_mean_variance": float(state.var(0, unbiased=False).mean()),
                "hidden_mean_variance": float(hidden.var(0, unbiased=False).mean()),
                "seconds_training": elapsed,
                "gpu_allocated_bytes": torch.cuda.memory_allocated() if device.type == "cuda" else 0,
            }
            journal.write(json.dumps(record, allow_nan=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            print(f"seed={seed} {tag} objective={record['objective_pre_update']:.6g}", flush=True)
            fit_record = {key: value for key, value in record.items() if key not in ("arm", "seed")}
            yield tag, deepcopy(encoder).cpu(), fit_record
            start = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "state", "v4", "out", "config"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    budget = json.loads(args.config.read_text())
    device = torch.device(args.device)
    torch.set_num_threads(budget["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = args.v4 / "natural_proxy.py"
    spec = importlib.util.spec_from_file_location("historical_natural_proxy", source)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    args.out.mkdir(parents=True, exist_ok=False)
    checks = {
        "device": args.device,
        "device_name": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "frozen_natural_proxy_sha256": sha256(source.read_bytes()).hexdigest(),
        **preflight(device),
    }
    (args.out / "preflight.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("Synthetic preflight passed", flush=True)
    with (args.out / "optimizer_progress.jsonl").open("x") as journal:
        frozen.encode_arms = lambda x, y, phase, seed, _: train_snapshots(
            x, y, phase, seed, budget, device, journal
        )
        frozen.run(args.prior, args.state, args.out / "frozen_eval", budget)


if __name__ == "__main__":
    main()
