"""Condition the existing four-dimensional native increment on measured branch support."""
from pathlib import Path
import numpy as np
import torch
from native_readout import Native
from operators import interaction, ridge_coef


def directions(y, a, w, kind, rank):
    if kind == "pca":
        score = np.sqrt(w[:, None]) * y
    elif kind == "inverse":
        # Ridge inverse dynamics on both orientations (+dy,+da), (-dy,-da).
        v = np.sqrt(w[:, None]) * y
        u = np.sqrt(w[:, None]) * a
        scale = max(np.trace(v @ v.T) / len(v), 1e-8)
        score = (v.T @ np.linalg.solve(v @ v.T + .3 * scale * np.eye(len(v)), u)).T
    else:
        score = (a.T * w) @ y
    _, s, vt = np.linalg.svd(score, full_matrices=False)
    return vt[:min(rank, int((s > max(1e-12, s[0]*1e-8)).sum()))]


def native_latent(net, z, a):
    z = torch.as_tensor(z, dtype=torch.float32)
    a = torch.as_tensor(a, dtype=torch.float32)
    return net.operator(z[:, None], torch.ones((len(z), 1), dtype=torch.bool),
                        a[:, None], torch.zeros_like(a[:, None]),
                        source_kind="pretreatment", spatial_mode="off")["delta_self"][:, 0]


class BranchTransition:
    def __init__(self, fold, archive):
        self.f = f = fold
        archive = Path(archive)
        archive.mkdir(parents=True, exist_ok=True)
        self.path = archive
        self.w = f.pw / f.pw.sum()
        self.a = a = f.action
        self.ad = a[f.i] - a[f.j]
        self.group = f.d["g"]
        self.z = f.z["open"]
        self.center = self.z[f.train].mean(0)
        self.main = a @ ridge_coef(self.ad, f.dy, self.w, .6)
        self.common_anchor = f.base.mean(0)
        self.members = []
        self.cache = {}
        target = torch.as_tensor(f.dy-f.base[f.i]+f.base[f.j], dtype=torch.float32)
        w = torch.as_tensor(self.w, dtype=torch.float32)
        for seed in (17, 41):
            path = archive / f"native_{seed}.pt"
            torch.manual_seed(seed)
            before, after = Native(), Native()
            after.load_state_dict(before.state_dict())
            if path.exists():
                after.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            else:
                optimizer = torch.optim.Adam(after.parameters(), lr=.004)
                zz = torch.tensor(self.z[self.group], dtype=torch.float32)
                aa = torch.tensor(a, dtype=torch.float32)
                with torch.no_grad():
                    initial = before(zz, aa)
                for _ in range(6):
                    p = after(zz, aa) - initial
                    loss = ((p[f.i]-p[f.j]-target).square().mean(1)*w).sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                torch.save(after.state_dict(), path)
            self.members.append((before.eval(), after.eval()))

    def raw(self, z, tag):
        if tag not in self.cache:
            answers = []
            with torch.no_grad():
                for before, after in self.members:
                    rowz = z[self.group]
                    parts = []
                    for net in (before, after):
                        v = native_latent(net, rowz, self.a).numpy().astype(float)
                        weight = net.readout.weight.detach().numpy().astype(float)
                        parts.append((v, weight))
                    answers.append(parts)
            self.cache[tag] = answers
        return self.cache[tag]

    def native(self, z, tag, basis=None, centered=True):
        ref = self.raw(np.broadcast_to(self.center, self.z.shape), "reference")
        total = np.zeros_like(self.f.base)
        for member, origin in zip(self.raw(z, tag), ref):
            for sign, (value, weight), (ref_value, _) in zip((-1, 1), member, origin):
                h = value-ref_value if centered else value
                if basis is not None:
                    # Lift train-only observed directions through the frozen decoder.
                    m = basis @ weight
                    h = h @ (np.linalg.pinv(m, rcond=1e-7) @ m)
                total += .5 * sign * (h @ weight.T)
        return total

    def original(self, z, tag):
        return self.f.base + self.native(z, tag, centered=False)

    def atom(self, spec, z, tag, ordinary_pca=False, no_state=False):
        main_mix, amp, native_gain, kind, rank, extra, mask, support = spec
        f = self.f
        zfit = self.z
        if no_state:
            z = np.broadcast_to(self.center, z.shape)
            tag = "reference"
        main = ((1-main_mix)*(f.base-self.common_anchor) + main_mix*self.main)*amp
        main += self.common_anchor
        basis = None
        if kind:
            basis = directions(f.dy, self.ad, self.w, "pca" if ordinary_pca else kind, rank)
        h = self.native(z, tag, basis=basis)
        pred = main + native_gain*h
        if not extra:
            return pred
        pfit = main + native_gain*self.native(zfit, "open", basis=basis)
        target = (f.dy-pfit[f.i]+pfit[f.j]) @ basis.T
        zs = zfit[self.group[f.i]]-self.center
        query = interaction((z-self.center)[self.group], self.a)
        design = interaction(zs, self.ad)
        designs = [design]
        if mask:
            for axis in range(zs.shape[1]):
                masked = zs.copy()
                masked[:, axis] = 0
                designs.append(interaction(masked,self.ad))
        coef = ridge_coef(np.vstack(designs), np.tile(target,(len(designs),1)),
                          np.tile(self.w,len(designs)), 2.)
        if support:
            u,s,vt = np.linalg.svd(design*np.sqrt(self.w[:,None]),full_matrices=False)
            b = vt[s>max(1e-12,s[0]*1e-7)]
            # Linear projector keeps per-action effects coherent when differenced.
            query = query @ b.T @ b
        return pred+extra*((query @ coef) @ basis)

    def predict(self, history, specs, z=None, tag="open", ordinary_pca=False, no_state=False):
        z = self.z if z is None else z
        if no_state:
            z = np.broadcast_to(self.center,z.shape)
            tag = "reference"
        p = self.original(z, tag)
        for n in history:
            spec, amount = specs[n]
            q = self.atom(spec,z,tag,ordinary_pca,no_state)
            p = (1-amount)*p + amount*q
        return p
