"""Compare a protected response projection and free attention on abstract tokens."""
import csv
import json
from pathlib import Path
from statistics import mean

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
ARMS = ("linear", "attention", "unrestricted_hybrid", "protected_hybrid")


class Response(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.theta = nn.Linear(2, 1, bias=False)
        self.embed = nn.Linear(3, 16)
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        self.readout = nn.Linear(16, 2)

    def forward(self, tokens, moment, contrast):
        if self.mode == "linear":
            response = torch.zeros_like(moment)
        else:
            x = self.embed(tokens)
            response = self.readout(self.attention(x, x, x, need_weights=False)[0].mean(1))
        if self.mode == "protected_hybrid":
            response = response * response.new_tensor([0, 1])
        if self.mode != "attention":
            response = response + torch.cat((self.theta(moment), torch.zeros_like(response[:, :1])), dim=1)
        return contrast * response


def samples(rng, count, environment, changed):
    tokens = torch.randn(count, 8, 2, generator=rng)
    scale = 1.0 if environment == 0 else 1.8
    tokens[..., 1] = scale * tokens[..., 1] + 0.55 * tokens[..., 0]
    centered = tokens - tokens.mean(1, keepdim=True)
    covariance = centered.transpose(1, 2) @ centered / tokens.shape[1]
    contrast = (torch.rand(count, 1, generator=rng) * 2 - 1) if environment == 0 else torch.full((count, 1), .5)
    field = torch.tensor([.7, -.45]) if not changed else torch.tensor([-.25, .65])
    auxiliary = torch.tanh(tokens.square().mean((1, 2)) - 1.2)
    target = contrast * torch.stack(((covariance @ field)[:, 0], auxiliary), dim=1)
    values = torch.cat((tokens, contrast[:, None].expand(-1, 8, -1)), dim=2)
    return values, covariance[:, 0], contrast, target


def trial(seed):
    rng = torch.Generator().manual_seed(seed)
    train = samples(rng, 256, 0, False)
    validation = samples(rng, 96, 0, False)
    test = samples(rng, 96, 1, False)
    tokens, moment, contrast, target = test
    changed = torch.cat((contrast * (moment @ torch.tensor([-.25, .65]))[:, None], target[:, 1:]), 1)
    rows, selections = [], []
    for arm in ARMS:
        torch.manual_seed(seed)
        model = Response(arm)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
        best, weights = float("inf"), None
        for step in range(1, 121):
            optimizer.zero_grad()
            loss = (model(*train[:3]) - train[-1]).square().mean()
            loss.backward()
            optimizer.step()
            if step in (30, 60, 90, 120):
                with torch.no_grad():
                    score = float((model(*validation[:3]) - validation[-1]).square().mean())
                if score < best:
                    best, selected = score, step
                    weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        model.load_state_dict(weights)
        with torch.no_grad():
            prediction = model(tokens, moment, contrast)
            null = model(tokens, moment, torch.zeros_like(contrast))
            assert torch.count_nonzero(null) == 0
            if arm == "protected_hybrid":
                torch.testing.assert_close(
                    prediction[:, :1], contrast * model.theta(moment), rtol=0, atol=0)
            selections.append({"seed": seed, "arm": arm, "step": selected, "validation_mse": best,
                               "trainable_parameters": sum(p.numel() for p in model.parameters()
                                                           if p.grad is not None)})
            for regime, truth in (("stable", target), ("changed", changed)):
                for unit, error in enumerate((prediction - truth).abs().tolist()):
                    rows.append({"seed": seed, "unit": unit, "regime": regime, "arm": arm,
                                 "protected_error": error[0], "auxiliary_error": error[1]})
    return rows, selections


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, selections = [], []
    for seed in (7, 17, 29):
        scores, fitted = trial(seed)
        rows.extend(scores)
        selections.extend(fitted)
    summary = {}
    for regime in ("stable", "changed"):
        summary[regime] = {}
        for arm in ARMS:
            selected = [r for r in rows if r["regime"] == regime and r["arm"] == arm]
            summary[regime][arm] = {field.replace("_error", "_rmse"): mean(
                r[field] ** 2 for r in selected) ** .5 for field in ("protected_error", "auxiliary_error")}
    with (ROOT / "unit_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    (ROOT / "result.json").write_text(json.dumps({"torch": str(torch.__version__), "summary": summary,
                                                  "selection": selections}, indent=2) + "\n", encoding="utf-8")
