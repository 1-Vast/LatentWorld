"""Numerical and synthetic checks for the preregistered moment state."""
from pathlib import Path
import sys

import numpy as np
import torch

from prepare import save
from probe import fit_set_features


def moments(particles, valid):
    x = torch.where(valid[..., None], particles, 0)
    n = valid.sum(-1)
    if (n < 2).any():
        raise ValueError("covariance requires at least two valid particles")
    mean = x.sum(-2) / n[..., None]
    residual = torch.where(valid[..., None], x - mean[..., None, :], 0)
    covariance = residual.transpose(-2, -1) @ residual / (n[..., None, None] - 1)
    return mean, covariance


def advance(mean, cov, u, v, diffusion, drift, hours, clock, action, reference):
    if not torch.isfinite(hours).all() or (hours < 0).any():
        raise ValueError("elapsed hours must be finite and nonnegative")
    eta = torch.log1p(hours / 24)
    transform = torch.eye(cov.shape[-1], device=cov.device) + eta[..., None, None] * (u @ v.mT)
    nxt = transform @ cov @ transform.mT + eta[..., None, None] * (diffusion @ diffusion.mT)
    return mean + eta[..., None] * (drift + (action - reference)), (nxt + nxt.mT) / 2, clock + hours


def readback(residual, mean, covariance):
    centered = residual - residual.mean(-2, keepdim=True)
    result = []
    for part, loc, cov in zip(centered, mean, covariance):
        values, axes = torch.linalg.eigh(part.mT @ part / (len(part) - 1))
        if len(part) <= part.shape[-1] or values[0] <= values[-1] * 1e-6:
            result.append(None)
            continue
        white = (part @ axes * values.rsqrt()) @ axes.mT
        result.append(loc + white @ torch.linalg.cholesky(cov).mT)
    return result


def synthetic():
    rng = np.random.default_rng(17)
    a = np.tile([-1., 1.], 32)
    b = np.tile([-np.sqrt(2), 0., 0., np.sqrt(2)], 16)
    sets = np.stack([a, b])
    def fit(x, y, z):
        return z @ np.linalg.lstsq(x, y, rcond=1e-7)[0]
    train = rng.permutation(np.tile([0, 1], 100))
    test = rng.permutation(np.tile([0, 1], 40))
    x = np.column_stack((np.ones(2), sets.mean(1), sets.var(1)))
    encode = fit_set_features({"positive": a[:, None]}, 7)
    full = np.c_[x, np.stack([encode(cloud[:, None]) for cloud in sets])]
    truth = (sets**4).mean(1)
    p0 = {arm: float(np.mean((fit(z[train], truth[train], z[test]) - truth[test])**2))
          for arm, z in (("moments", x), ("shallow_set_features", full))}
    a = np.array([[0.8, 0.1], [-0.1, 0.9]])
    q = np.diag([0.05, 0.08])
    initial = rng.normal(size=(420, 2))
    c0 = np.array([z @ z.T / len(z) for z in rng.normal(size=(420, 2, 2))])
    transition = lambda m, c: (m @ a.T, a @ c @ a.T + q)
    m1, c1 = transition(initial, c0)
    m2, c2 = transition(m1, c1)
    v0 = np.column_stack((np.ones(420), initial, c0[:, 0, 0], c0[:, 0, 1], c0[:, 1, 1]))
    v1 = np.column_stack((m1, c1[:, 0, 0], c1[:, 0, 1], c1[:, 1, 1]))
    v2 = np.column_stack((m2, c2[:, 0, 0], c2[:, 0, 1], c2[:, 1, 1]))
    h1 = fit(v0[:300], v1[:300], v0[300:])
    h2 = fit(v0[:300], v1[:300], np.c_[np.ones(120), h1])
    p1 = dict(h1_rmse=float(np.mean((h1-v1[300:])**2)**0.5), h2_rmse=float(np.mean((h2-v2[300:])**2)**0.5))
    history = rng.choice([-1., 1.], size=500)
    schedule = rng.choice([-1., 1.], size=500)
    state = rng.normal(size=500)
    now = np.column_stack((np.ones(500), schedule, state))
    with_history = np.c_[now, history]
    p2 = {}
    for tag, y in (("positive", schedule + history), ("no_history", schedule)):
        p2[tag] = {arm: float(np.mean((fit(z[:350], y[:350], z[350:]) - y[350:])**2))
                   for arm, z in (("current", now), ("current_and_history", with_history))}
    n0 = {}
    y = schedule + rng.normal(scale=0.1, size=500)
    for tag, z in (("schedule", now[:, :2]), ("own", now), ("swap", np.c_[now[:, :2], rng.permutation(state)])):
        n0[tag] = float(np.mean((fit(z[:350], y[:350], z[350:]) - y[350:])**2))
    support = np.c_[rng.normal(size=100), np.zeros(100)]
    _, sv, vt = np.linalg.svd(support, full_matrices=False)
    query = np.array([0., 1.])
    n1 = dict(rank=int((sv > 1e-10).sum()), query_residual=float(np.linalg.norm(query - query @ vt[:1].T @ vt[:1])))
    assert p0["shallow_set_features"] <= 0.1 and abs(p0["moments"] - 0.25) < 1e-8
    assert p1["h2_rmse"] < 1e-8 and p2["positive"]["current_and_history"] < 1e-8
    assert abs(n0["own"] - n0["swap"]) < 0.003 and n1 == {"rank": 1, "query_residual": 1.0}
    return dict(P0=p0, P1=p1, P2=p2, N0=n0, N1=n1)


def verify(device):
    torch.manual_seed(7)
    batch, dim, rank = 4, 16, 4
    x = torch.randn(batch, 64, dim, device=device)
    valid = torch.arange(64, device=device)[None] < torch.tensor([8, 16, 32, 64], device=device)[:, None]
    mean, cov = moments(x, valid)
    perm = torch.randperm(64, device=device)
    m2, c2 = moments(torch.where(valid[..., None], x, 1e6)[:, perm], valid[:, perm])
    error_mask = max((m2 - mean).abs().max().item(), (c2 - cov).abs().max().item())
    args = [torch.randn(batch, dim, rank, device=device) / 10 for _ in range(3)]
    drift = torch.randn(batch, dim, device=device, requires_grad=True)
    action = torch.randn(batch, dim, device=device)
    hours = torch.tensor([0., 24., 456., 528.], device=device)
    clock = torch.zeros_like(hours)
    nxt, ncv, time = advance(mean, cov, *args, drift, hours, clock, action, action)
    ref, _, _ = advance(mean, cov, *args, drift, hours, clock, action-1, action-1)
    ref_error = (nxt - ref).abs().max().item()
    eigen = torch.linalg.eigvalsh(ncv)
    relative_minimum = (eigen[:, 0] / eigen[:, -1].clamp_min(1)).min().item()
    torch.testing.assert_close(nxt[0], mean[0])
    torch.testing.assert_close(ncv[0], cov[0])
    assert torch.equal(time, hours)
    assert error_mask < 1e-5 and ref_error < 1e-6 and relative_minimum >= -1e-6
    for invalid in (-1., float("nan")):
        try:
            advance(mean, cov, *args, drift, torch.full_like(hours, invalid), clock, action, action)
        except ValueError:
            continue
        raise AssertionError("invalid time admitted")
    stabilized = ncv + 0.01 * torch.eye(dim, device=device)
    generated = readback(x, nxt, stabilized)
    assert all(t is not None for t in generated)
    assert readback(x[:, :8], nxt, stabilized) == [None] * batch
    back_mean, back_cov = moments(torch.stack(generated), torch.ones_like(valid))
    err_mean = ((back_mean - nxt).norm() / nxt.norm()).item()
    err_cov = ((back_cov - stabilized).norm() / stabilized.norm()).item()
    assert max(err_mean, err_cov) <= 1e-4
    decoder = torch.nn.Linear(dim, dim, device=device).requires_grad_(False)
    edge = decoder(nxt).square().mean()
    second, _, _ = advance(nxt, ncv, *args, drift, hours, time, action, action)
    open_loss = decoder(second).square().mean()
    derivatives = [torch.autograd.grad(loss, drift, retain_graph=True)[0].norm().item() for loss in (edge, open_loss)]
    velocity = torch.nn.Linear(dim, dim, device=device)
    tau = torch.rand(batch, 64, 1, device=device)
    noise = torch.randn_like(x)
    flow_loss = (velocity((1-tau)*noise + tau*x) - (x-noise)).square().mean()
    derivatives.append(torch.autograd.grad(flow_loss, velocity.weight)[0].norm().item())
    assert min(derivatives) > 0 and np.isfinite(derivatives).all() and decoder.weight.grad is None
    return dict(mask_error=error_mask, reference_error=ref_error, relative_min_eigenvalue=relative_minimum,
                mean_readback_error=err_mean, covariance_readback_error=err_cov,
                edge_open_fm_gradient_norm=derivatives, invalid_time_rejected=True, rank_fallback=True,
                torch=torch.__version__, device=device)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    save(out / "synthetic_verification.json", dict(numerical=verify("cpu"), cases=synthetic()))
