"""Compare trainable residual attention with matched constrained and free arms."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import temporal as study


class Residual(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.tokens = nn.Linear(width, 16)
        self.query = nn.Parameter(torch.zeros(1, 1, 16))
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True) if attention else None
        self.norm = nn.LayerNorm(16)
        self.readout = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, width))

    def forward(self, cells):
        values = self.tokens(cells)
        pooled = values.mean(1)
        if self.attention is not None:
            query = self.query.expand(len(cells), -1, -1) + pooled[:, None]
            values = self.attention(query, values, values, need_weights=False)[0][:, 0]
            pooled = pooled + values
        return self.readout(self.norm(pooled))


def subsample(cells, indices, basis, seed):
    blocks = []
    for pos in indices:
        cloud = cells[pos]
        rng = np.random.default_rng([seed, int(pos)])
        rows = rng.choice(len(cloud), 32, replace=len(cloud) < 32)
        blocks.append(cloud[rows] @ basis)
    return np.stack(blocks)


def train_residual(source, query, target, seed, mode, cap):
    torch.manual_seed(seed)
    model = Residual(target.shape[1], mode != "mean_pool")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    outcome = torch.tensor(target, dtype=torch.float32)
    source = torch.tensor(source, dtype=torch.float32)
    query = torch.tensor(query, dtype=torch.float32)

    def project(value):
        return value * (cap / value.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp(max=1)

    model.train()
    for _ in range(100):
        raw = model(source)
        forecast = project(raw) if mode == "bounded" else raw
        loss = (forecast - outcome).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        raw = model(query)
        estimate = project(raw) if mode == "bounded" else raw
        torch.testing.assert_close(model(query.flip(1)), raw, atol=1e-6, rtol=1e-5)
        return estimate.numpy(), int((raw.norm(dim=1) > cap).sum()), float(loss.detach())


def evaluate(groups, cells):
    rna = np.stack([cloud.mean(0) for cloud in cells])
    _, basis, _, _, _ = study.coordinates(groups, cells, rna)
    source, target, _ = study.unpack(study.ordered_pairs(groups, 1, 3, "train"))
    query, actual, unit = study.unpack(study.ordered_pairs(groups, 1, 3, "test"))
    scores, audits = {}, {}
    # Each arm gets the same sampled source cells and full training population targets.
    for seed in (7, 17, 29):
        raw_train = subsample(cells, source, np.eye(rna.shape[1]), seed)
        raw_test = subsample(cells, query, np.eye(rna.shape[1]), seed)
        x, q = raw_train.mean(1), raw_test.mean(1)
        shift = rna[target] - x
        reference = shift.mean(0)
        z = (shift - reference) @ basis
        pooled = np.concatenate((x, q))
        normalized = study.standardized(pooled, np.arange(len(x)))
        a, b = normalized[:len(x)], normalized[len(x):]
        fitted = study.ridge(a, z, a)
        prior = study.ridge(a, z, b)
        cap = float(np.median(np.linalg.norm(z - fitted, axis=1))) * 0.25
        tokens_train = raw_train @ basis
        tokens_test = raw_test @ basis
        mu = tokens_train.mean((0, 1))
        scale = tokens_train.std((0, 1)).clip(min=0.05)
        tokens_train, tokens_test = (tokens_train - mu) / scale, (tokens_test - mu) / scale
        frozen = q + reference + prior @ basis.T
        predictions = {"frozen_linear": frozen, "full_linear": q + study.ridge(a, shift, b)}
        audits[str(seed)] = {"cap": cap}
        for mode in ("mean_pool", "free_attention", "bounded"):
            estimate, clipped, training_mse = train_residual(tokens_train, tokens_test, z - fitted, seed, mode, cap)
            predictions[mode] = frozen + estimate @ basis.T
            audits[str(seed)][mode] = {"queries_exceeding_cap_before_projection": clipped,
                                      "training_mse": training_mse}
        scores[str(seed)] = {name: study.metric(v, rna[actual], unit) for name, v in predictions.items()}
    return {"train": len(source), "test": len(query), "scores": scores, "audits": audits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    groups, cells = study.DATA.load_archive(args.archive)
    result = evaluate(groups, cells)
    result.update(script_sha256=study.DATA.digest(Path(__file__)), torch=str(torch.__version__))
    names = result["scores"]["7"]
    result["mean_rmse"] = {name: float(np.mean([s[name]["rmse"] for s in result["scores"].values()]))
                           for name in names}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["mean_rmse"]))


if __name__ == "__main__":
    main()
