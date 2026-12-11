"""Cuomo stage prediction with the production anchored transition and latent Flow."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reusable import PopulationState, ReusableWorld
from src.world.config import WorldConfig

HERE = Path(__file__).resolve().parent
MODES = ("single", "roll", "probe", "no_source", "direct")
UPDATES = 100
N = 16


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def source(x):
    return dict(x=x, observed=torch.ones_like(x, dtype=torch.bool),
                valid=torch.ones(x.shape[:2], dtype=torch.bool))


def world():
    # Singleton anchor groups and a fixed identity RNA readout make units comparable.
    config = WorldConfig(genes=N, groups=N, latent=N + 1, width=16, heads=2,
                         encoder_depth=1, decoder_depth=1, flow_depth=1,
                         context_depth=1, slots=2, action_dim=1, context_dim=2,
                         modality_dropout=0)
    m = ReusableWorld(config)
    with torch.no_grad():
        for param in m.decoder.parameters():
            param.zero_()
        m.decoder.skip.weight[:, :N].copy_(torch.eye(N))
    m.freeze_representation()
    return m


def advance(m, s, stage, noise):
    b = len(s.raw)
    # These are observation stages, not administered drugs. Equal null action.
    action = torch.zeros(b, 1, 1)
    protocol = torch.zeros(b, 2)
    protocol[:, stage] = 1
    return m.step(s, action, reference=action, context=protocol,
                  context_mask=torch.ones_like(protocol, dtype=torch.bool),
                  n=N, steps=1, noise=noise.expand(b, -1, -1))


def fit_ridge(x, y):
    mx, my = x.mean(0), y.mean(0)
    a = x - mx
    w = torch.linalg.solve(a.T @ a + torch.eye(x.shape[1]), a.T @ (y - my))
    return lambda v: (v - mx) @ w + my


def population_loss(pred, mean, std):
    return F.mse_loss(pred.mean(1), mean) + 0.2 * F.mse_loss(pred.std(1, unbiased=False), std)


def fit(mode, seed, x, y, sd, train):
    torch.manual_seed(seed)
    m = world()
    optimizer = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=.002)
    with torch.no_grad():
        states = [m.observe(source(x[train, t])).raw.detach() for t in (0, 1)]
    probe = fit_ridge(x[train, 1].mean(1), y[train, 2])
    batch_rng = torch.Generator().manual_seed(348 + seed)
    noise_rng = torch.Generator().manual_seed(988 + seed)
    trace = []
    for i in range(UPDATES):
        k = torch.randperm(len(train), generator=batch_rng)[:12]
        ids = train[k]
        noise = [torch.randn(1, N, N + 1, generator=noise_rng) for _ in range(2)]
        inputs = [s[k] for s in states]
        if mode == "no_source":
            inputs = [torch.zeros_like(s) for s in inputs]
        s0, s1 = [PopulationState(s, torch.ones(s.shape[:2], dtype=torch.bool), {}) for s in inputs]
        mid = advance(m, s0, 0, noise[0])
        mid_rna = m.readout(mid)
        second_source = s0 if mode == "direct" else s1
        restarted = m.readout(advance(m, second_source, 1, noise[1]))
        l1 = population_loss(mid_rna, y[ids, 1], sd[ids, 1])
        l2 = population_loss(restarted, y[ids, 2], sd[ids, 2])
        loss = (l1 + l2) / 2
        if mode in ("roll", "probe", "no_source"):
            terminal = m.readout(advance(m, mid, 1, noise[1]))
            loss = (l1 + l2 + population_loss(terminal, y[ids, 2], sd[ids, 2])) / 3
        if mode == "probe":
            loss = loss + 0.25 * F.mse_loss(probe(mid_rna.mean(1)), probe(x[ids, 1].mean(1)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i in (0, UPDATES - 1):
            trace.append(float(loss.detach()))
    return m.eval(), trace, probe


def evaluate(m, mode, x, ids, env, budget):
    noise_rng = torch.Generator().manual_seed(9422)
    noise = [torch.randn(1, N, N + 1, generator=noise_rng) for _ in range(2)]
    s0, s1 = [m.observe(source(x[ids, t, :b])) for t, b in ((0, budget), (1, N))]
    if mode == "no_source":
        s0, s1 = [PopulationState(torch.zeros_like(s.raw), s.valid, {}) for s in (s0, s1)]
    mid = advance(m, s0, 0, noise[0])
    def last(s):
        return m.readout(advance(m, s, 1, noise[1]))
    perm = np.arange(len(ids))
    for e in np.unique(env[ids]):
        sub = np.flatnonzero(env[ids] == e)
        assert len(sub) > 1
        perm[sub] = np.roll(sub, 1)
    swap = lambda s: PopulationState(s.raw[perm], s.valid[perm], {})
    collapse = PopulationState(mid.raw.mean(1, keepdim=True).expand_as(mid.raw), mid.valid, {})
    return {"open": last(mid), "restart": last(s1), "swap_predicted": last(swap(mid)),
            "swap_measured": last(swap(s1)), "collapse": last(collapse),
            "direct": last(s0), "middle": m.readout(mid)}


def score(pred, means, stds, cells, blocks):
    scale = np.sqrt(pred.shape[-1])
    energy = (2 * torch.cdist(pred, cells).mean((1, 2)) - torch.cdist(pred, pred).mean((1, 2))
              - torch.cdist(cells, cells).mean((1, 2))) / scale
    sq = (pred.mean(1) - means).square().mean(1)
    std_sq = (pred.std(1, unbiased=False) - stds).square().mean(1)
    return {key: {"rmse": float(sq[blocks == key].mean().sqrt()),
                  "std_rmse": float(std_sq[blocks == key].mean().sqrt()),
                  "energy": float(energy[blocks == key].mean())} for key in np.unique(blocks)}


def run(seed):
    d = np.load(HERE / "panel.npz")
    train = torch.tensor(np.flatnonzero(d["labels"] == "train"))
    ids = np.flatnonzero(d["labels"] == "test")
    blocks = d["unit"][ids]
    x, y, sd = map(tensor, (d["draws"], d["means"], d["stds"]))
    center = x[train, 0].mean((0, 1))
    x, y = x - center, y - center
    result = {"seed": seed, "updates": UPDATES, "tensor_center": center.tolist(), "models": {}}
    predictions = {"test_panel_rows": ids}
    def mean_scores(v, t):
        return {k: float((v[blocks == k] - y[ids, t][blocks == k]).square().mean().sqrt())
                for k in np.unique(blocks)}
    result["baselines"] = {
        "persistence": mean_scores(x[ids, 0].mean(1), 2),
        "stage_only": mean_scores(y[train, 2].mean(0).expand(len(ids), -1), 2),
        "direct_ridge": mean_scores(fit_ridge(x[train, 0].mean(1), y[train, 2])(x[ids, 0].mean(1)), 2),
        "restart_ridge": mean_scores(fit_ridge(x[train, 1].mean(1), y[train, 2])(x[ids, 1].mean(1)), 2)}
    for mode in MODES:
        m, trace, probe = fit(mode, seed, x, y, sd, train)
        rec = result["models"][mode] = {"trace": trace, "scores": {}}
        with torch.no_grad():
            for budget in (N, 4):
                paths = evaluate(m, mode, x, ids, d["experiment"], budget)
                rec["scores"][budget] = {}
                names = ("direct",) if mode == "direct" else ("open", "restart", "middle", "swap_measured", "swap_predicted", "collapse")
                for name in names:
                    t = 1 if name == "middle" else 2
                    rec["scores"][budget][name] = score(paths[name], y[ids, t], sd[ids, t], x[ids, t], blocks)
                    # Save in observed RNA units so another scorer can start from the raw readout.
                    predictions[f"{mode}_{budget}_{name}"] = (paths[name] + center).numpy()
                if mode in ("single", "roll", "probe"):
                    rec["scores"][budget]["path_gap"] = float((paths["open"].mean(1)-paths["restart"].mean(1)).square().mean().sqrt())
    (HERE / f"fit-{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    np.savez_compressed(HERE / f"predictions-{seed}.npz", **predictions)
    print("completed", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    torch.set_num_threads(1)
    run(parser.parse_args().seed)
