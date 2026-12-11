"""Paired population pilot. Fit and retain all models/predictions on the server."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, kl_divergence


SEEDS = (7, 29, 97)
ARMS = ("rna", "paired", "shuffled", "no_displacement")
FIT = ("2-1", "2-2", "4-1")
SOURCES = ("2-3", "4-2")


def mlp(d, out):
    return nn.Sequential(nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, out))


class RootFlow(nn.Module):
    def __init__(self, r, m, genes):
        super().__init__()
        self.rna_root = mlp(r, 12)
        self.motif_root = mlp(m, 8)
        self.clock = mlp(r + m, 2)
        self.motion = mlp(10, 10)
        self.rna = mlp(10, genes)
        self.motif = mlp(10, m)

    def infer(self, r, m, sample):
        mr, lr = self.rna_root(r).chunk(2, 1)
        mm, lm = self.motif_root(m).chunk(2, 1)
        mu = torch.cat((mr, mm), dim=1)
        lv = torch.cat((lr, lm), dim=1).clamp(-7, 3)
        a, b = (nn.functional.softplus(self.clock(torch.cat((r, m), 1))) + 1).chunk(2, 1)
        posterior = Beta(a, b)
        z = mu + torch.randn_like(mu) * (.5 * lv).exp() if sample else mu
        t = posterior.rsample() if sample else posterior.mean
        kz = .5 * (lv.exp() + mu.square() - 1 - lv).mean()
        kt = kl_divergence(posterior, Beta(torch.ones_like(a), torch.ones_like(b))).mean()
        return z, t, posterior.mean, kz, kt

    def advance(self, z, h):
        # Shared field and two explicit midpoint substeps per segment.
        dt = h / 2
        for _ in range(2):
            z = z + dt * self.motion(z + .5 * dt * self.motion(z))
        return z


def load_data(where):
    with np.load(where / "sctie.npz") as a, np.load(where / "motif.npz") as b:
        g = a["group"]
        assert np.array_equal(a["barcode"], b["barcode"])
        assert len(np.unique(a["barcode"])) == 7168
        return a["x"].astype("f4"), b["a"].astype("f4"), g


def scale(v, train):
    m, sd = v[train].mean(0), np.maximum(.05, v[train].std(0))
    return torch.from_numpy((v - m) / sd), m, sd


def permutations(group, seed):
    out = np.arange(len(group))
    rng = np.random.default_rng(seed)
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        out[rows] = rng.permutation(rows)
    return out


def fit(model, arm, r, r_all, m, group, seed):
    rng = np.random.default_rng(seed)
    missing_rng = np.random.default_rng(1261 + seed)
    by = {g: np.flatnonzero(group == g) for g in FIT}
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    true_delta = r_all[by["4-1"]].mean(0) - .5 * sum(r_all[by[g]].mean(0) for g in FIT[:2])
    for _ in range(360):
        ix = np.concatenate([rng.choice(by[g], 48, replace=False) for g in FIT])
        tz = torch.tensor([.2] * 96 + [.6] * 48)[:, None]
        observed_m = m[ix]
        if arm in ("aux_train", "shuffled_aux_train"):
            available = torch.as_tensor(missing_rng.random(len(ix)) < .5)
            observed_m = observed_m * available[:,None]
        z, t, loc, kz, kt = model.infer(r[ix], observed_m, True)
        now = model.advance(z, t)
        xr = model.rna(now)
        loss = (xr - r_all[ix]).square().mean() + 4 * (loc - tz).square().mean() + .003 * kz + .0005 * kt
        if arm != "rna":
            loss = loss + .25 * (model.motif(now) - m[ix]).square().mean()
        if arm != "no_displacement":
            nxt = model.rna(model.advance(now[:96], .4))
            loss = loss + 2 * ((nxt - xr[:96]).mean(0) - true_delta).square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()


@torch.no_grad()
def forecast(model, r, m, group, readout, mean, sd, fixed=False):
    paths, clock = [], []
    for g in SOURCES:
        row = group == g
        root, t, _, _, _ = model.infer(r[row], m[row], False)
        clock.append(float(t.mean()))
        now = model.advance(root, torch.full_like(t, .4) if fixed else t)
        one = model.advance(now, .4)
        two = model.advance(one, .4)
        states = (now, one, two)
        paths.append([(model.rna(z).numpy().mean(0) * sd + mean)[readout] for z in states])
    return np.asarray(paths), np.array(clock)


def run(data, out):
    torch.set_num_threads(1)
    x, motif, group = load_data(data)
    train = np.isin(group, FIT)
    r_all, mean, sd = scale(x, train)
    m_all, _, _ = scale(motif, train)
    readout = np.arange(x.shape[1]) % 4 == 0
    r = r_all[:, ~readout]
    perm = permutations(group, 3581)
    preds, times = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            model = RootFlow(r.shape[1], m_all.shape[1], x.shape[1])
            m = torch.zeros_like(m_all) if arm == "rna" else m_all[perm] if arm == "shuffled" else m_all
            fit(model, arm, r, r_all, m, group, seed)
            torch.save(model.state_dict(), out / f"{arm}-{seed}.pt")
            key = f"{arm}-{seed}"
            preds[key], times[key] = forecast(model, r, m, group, readout, mean, sd)
            if arm == "paired":
                for label, extra, fixed in (("swap_at_test", m_all[perm], False), ("fixed_time", m, True)):
                    k = f"{label}-{seed}"
                    preds[k], times[k] = forecast(model, r, extra, group, readout, mean, sd, fixed)
    train_mean = x[group == "4-1"][:, readout].mean(0)
    preds["train_d4_mean"] = np.broadcast_to(train_mean, (2, 3, len(train_mean))).copy()
    a, b = r[train].numpy().astype(float), r_all[train][:, readout].numpy().astype(float)
    w = np.linalg.solve(a.T @ a + .1 * len(a) * np.eye(a.shape[1]), a.T @ b)
    for label in ["ridge_current"]:
        current = np.stack([r[group == g].numpy().mean(0) @ w * sd[readout] + mean[readout] for g in SOURCES])
        preds[label] = np.repeat(current[:, None, :], 3, axis=1)
    np.savez_compressed(out / "predictions.npz", **preds)
    np.savez_compressed(out / "clocks.npz", **times)
    hashes = {f: hashlib.sha256((data/f).read_bytes()).hexdigest() for f in ("motif.npz","sctie.npz")}
    (out/"manifest.json").write_text(json.dumps(dict(data_sha256=hashes, training=FIT, sources=SOURCES,
        nuclei={str(g):int((group==g).sum()) for g in np.unique(group)}, genes=x.shape[1],
        omitted_scored_genes=int(readout.sum()), motif=m_all.shape[1], seeds=SEEDS, updates=360,
        parameters=sum(p.numel() for p in model.parameters()), posterior_readout="means at evaluation",
        torch=torch.__version__),indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.data, args.out)
