"""Small, isolated R2.2 static representation comparison.

This script deliberately stays in the research directory. It compares identity,
PCA, a standard autoencoder, a masked autoencoder, and a fixed random-program
encoder on the frozen Tabula subset.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).square().mean().sqrt())


class AutoEncoder(nn.Module):
    def __init__(self, genes: int, latent: int = 24, width: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(genes, width), nn.GELU(), nn.Linear(width, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, width), nn.GELU(), nn.Linear(width, genes))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fixed_program_features(x: torch.Tensor, programs: torch.Tensor) -> torch.Tensor:
    weights = programs.abs().sum(0).clamp_min(1e-8)
    return (x @ programs) / weights


def run(args):
    started = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(args.data, allow_pickle=False)
    x = torch.from_numpy(data["x"].astype("float32"))
    roles = data["role"].astype("U")
    train = torch.from_numpy(np.flatnonzero(roles == "train"))
    val = torch.from_numpy(np.flatnonzero(roles == "val"))
    test = torch.from_numpy(np.flatnonzero(roles == "test"))
    genes = x.shape[1]
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)

    # PCA is fitted on training rows only.
    mean = x[train].mean(0)
    _, _, v = torch.pca_lowrank(x[train] - mean, q=args.latent, center=False)
    pca_train = (x[train] - mean) @ v
    pca_test = (x[test] - mean) @ v
    pca_recon = pca_test @ v.T + mean

    records = [{
        "model": "M0_raw_identity",
        "seed": args.seed,
        "split": "test",
        "rmse": 0.0,
        "masked_rmse": None,
        "steps": 0,
        "parameters": 0,
    }, {
        "model": "M1_PCA",
        "seed": args.seed,
        "split": "test",
        "rmse": rmse(pca_recon, x[test]),
        "masked_rmse": None,
        "steps": 0,
        "parameters": genes * args.latent + genes + args.latent,
    }]

    def fit(name, model, masked=False):
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        history = []
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            source = x[train]
            if masked:
                mask = torch.rand_like(source) < args.mask_ratio
                pred = model(source.masked_fill(mask, 0))
                loss = (pred[mask] - source[mask]).square().mean()
            else:
                pred = model(source)
                loss = (pred - source).square().mean()
            loss.backward()
            opt.step()
            if step in {1, args.steps // 2, args.steps}:
                with torch.no_grad():
                    val_pred = model(x[val])
                history.append({"step": step, "train_loss": float(loss), "val_rmse": rmse(val_pred, x[val])})
        with torch.no_grad():
            prediction = model(x[test])
            masked = torch.rand_like(x[test]) < args.mask_ratio
            masked_prediction = model(x[test].masked_fill(masked, 0))
        records.append({
            "model": name,
            "seed": args.seed,
            "split": "test",
            "rmse": rmse(prediction, x[test]),
            "masked_rmse": float((masked_prediction[masked] - x[test][masked]).square().mean().sqrt()),
            "steps": args.steps,
            "parameters": sum(p.numel() for p in model.parameters()),
            "history": history,
        })
        torch.save(model.state_dict(), out / f"{name}_seed_{args.seed}.pt")

    fit("M2_AE", AutoEncoder(genes, args.latent, args.width))
    fit("M3_masked_AE", AutoEncoder(genes, args.latent, args.width), masked=True)

    # Fixed random programs are a representation control. Their decoder is a
    # least-squares linear readout fitted only on training rows.
    generator = torch.Generator().manual_seed(args.seed + 1000)
    programs = torch.randn(genes, args.programs, generator=generator)
    program_train = fixed_program_features(x[train], programs)
    program_test = fixed_program_features(x[test], programs)
    design = torch.cat((program_train, torch.ones(len(train), 1)), 1)
    coef = torch.linalg.lstsq(design, x[train]).solution
    pred = torch.cat((program_test, torch.ones(len(test), 1)), 1) @ coef
    records.append({
        "model": "M4_random_program_linear",
        "seed": args.seed,
        "split": "test",
        "rmse": rmse(pred, x[test]),
        "masked_rmse": None,
        "steps": 0,
        "parameters": int(programs.numel() + coef.numel()),
    })
    np.savez_compressed(out / f"random_programs_seed_{args.seed}.npz", programs=programs.numpy())
    (out / f"records_seed_{args.seed}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    (out / "run_receipt.json").write_text(json.dumps({
        "data": str(Path(args.data).resolve()),
        "data_sha256": __import__("hashlib").sha256(Path(args.data).read_bytes()).hexdigest(),
        "seed": args.seed, "steps": args.steps, "mask_ratio": args.mask_ratio,
        "seconds": time.perf_counter() - started, "shape": list(x.shape),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--latent", type=int, default=24)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--programs", type=int, default=24)
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    run(parser.parse_args())
