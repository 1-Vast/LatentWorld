"""Compare analytic, independent and joint continuous flows on future RNA only."""
import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "2026-12-02-core-integration/architecture"))
from compare import PANEL, panels

SEEDS = (13, 37)
STEPS = 120
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name, data):
    (HERE / name).write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


@dataclass(frozen=True)
class Arm:
    diagonal: bool = False
    calendar: bool = False
    network: str = ""
    multi: bool = False
    tangent: bool = False
    rk4: bool = False
    clock: bool = False
    speed: bool = False


def candidate(i, best, neural, rounds):
    if i == 1:
        return Arm(), None
    if i == 2:
        return replace(Arm(), diagonal=True), 1
    if i == 3:
        return replace(Arm(**rounds[best - 1]["arm"]), calendar=True), best
    if i == 4:
        # Match the rank and calendar of R3 even if the new calendar failed admission.
        return replace(Arm(**rounds[2]["arm"]), network="independent"), 3
    if i == 5:
        return replace(Arm(**rounds[3]["arm"]), network="joint"), 4
    kwargs = {6: "multi", 7: "tangent", 8: "rk4", 9: "clock", 10: "speed"}
    return replace(Arm(**rounds[neural - 1]["arm"]), **{kwargs[i]: True}), neural


class Dynamics(nn.Module):
    def __init__(self, arm, train, hours):
        super().__init__()
        self.arm = arm
        self.register_buffer("hours", hours)
        self.register_buffer("unit", torch.tensor(float(np.median(hours.numpy()))))
        self.register_buffer("times", torch.cat([torch.zeros(1), torch.cumsum(hours / self.unit, 0)]))
        means = train.mean(0)
        residual = (train - means).flatten(0, 1)
        self.register_buffer("basis", torch.linalg.svd(residual, full_matrices=False)[2][:8])
        self.register_buffer(
            "centers", means if arm.calendar else means.mean(0).expand_as(means).clone()
        )
        self.lograte = nn.Parameter(torch.zeros(9 if arm.diagonal else 1))
        if arm.network:
            full = arm.network == "joint"
            hidden = 9 if full else 13
            in_size = (8 if full else 4) + int(arm.clock)
            self.nets = nn.ModuleList(
                nn.Sequential(nn.Linear(in_size, hidden), nn.Tanh(), nn.Linear(hidden, 4))
                for _ in range(2)
            )
            for net in self.nets:
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
        if arm.speed:
            self.speed = nn.Linear(8, 1)
            nn.init.zeros_(self.speed.weight)
            nn.init.zeros_(self.speed.bias)

    def components(self, x, start):
        residual = x - self.centers[start]
        z = residual @ self.basis.T
        return z, residual - z @ self.basis

    def field(self, z, clock, diagnostic):
        rate = F.softplus(self.lograte)
        drift = -z * (rate[:8] if self.arm.diagonal else rate)
        if self.arm.network:
            parts = []
            for i, net in enumerate(self.nets):
                own = z[:, 4 * i : 4 * i + 4]
                u = own
                if self.arm.network == "joint":
                    u = z
                    if diagnostic == "cross_off":
                        blank = torch.zeros_like(own)
                        u = torch.cat((own, blank) if i == 0 else (blank, own), dim=-1)
                if self.arm.clock:
                    u = torch.cat([u, clock / self.times[-1]], dim=1)
                parts.append(net(u))
            drift = drift + torch.cat(parts, dim=1)
        if self.arm.speed and diagnostic != "speed_off":
            drift = drift * torch.exp(0.45 * torch.tanh(self.speed(z)))
        return drift

    def advance(self, x, start, diagnostic="normal", return_velocity=False):
        z, tail = self.components(x, start)
        t = self.times[start, None]
        measured = self.hours[start, None] / self.unit
        h = torch.ones_like(measured) if diagnostic == "unit_interval" else measured
        rate = F.softplus(self.lograte)
        if return_velocity:
            dmean = (self.centers[start + 1] - self.centers[start]) / measured
            return dmean + self.field(z, t, diagnostic) @ self.basis - rate[-1] * tail
        if not self.arm.network:
            z = z * torch.exp(-h * (rate[:8] if self.arm.diagonal else rate))
        else:
            n = 8 if diagnostic == "refined" else 2
            ds = h / n
            for _ in range(n):
                k1 = self.field(z, t, diagnostic)
                k2 = self.field(z + ds * k1 / 2, t + ds / 2, diagnostic)
                if self.arm.rk4 or diagnostic == "refined":
                    k3 = self.field(z + ds * k2 / 2, t + ds / 2, diagnostic)
                    k4 = self.field(z + ds * k3, t + ds, diagnostic)
                    z = z + ds * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                else:
                    z = z + ds * k2
                t = t + ds
        return self.centers[start + 1] + z @ self.basis + torch.exp(-h * rate[-1]) * tail

    def forecast(self, x, diagnostic="normal"):
        edges = x.shape[1] - 1
        index = torch.arange(edges).repeat(len(x))
        one = self.advance(x[:, :-1].reshape(-1, 64), index, diagnostic).reshape(len(x), edges, 64)
        opened = [one[:, 0]]
        for step in range(1, edges):
            stage = torch.full((len(x),), step, dtype=torch.long)
            opened.append(self.advance(opened[-1], stage, diagnostic))
        return torch.stack((one, torch.stack(opened, 1)))


def tensor_predictions(model, data, diagnostic="normal"):
    with torch.no_grad():
        return model.forecast(data, diagnostic).numpy()


def summarize(pred, target, donors):
    error = np.sqrt(np.mean((pred.astype(float) - target[None, :, 1:]) ** 2, axis=-1))
    macro = np.mean([error[:, donors == d].mean(1) for d in np.unique(donors)], axis=0)
    return {"one": macro[0].tolist(), "open": macro[1].tolist(), "mean": float(macro.mean())}


def fit(arm, train, hours, seed):
    torch.manual_seed(seed)
    model = Dynamics(arm, train, hours)
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    duration = train.shape[1] - 1
    start = train[:, :-1].reshape(-1, 64)
    end = train[:, 1:].reshape_as(start)
    idx = torch.arange(duration).repeat(len(train))
    logs = []
    with torch.no_grad():
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
    for it in range(STEPS):
        opt.zero_grad()
        one = model.advance(start, idx)
        loss = F.mse_loss(one, end)
        if arm.multi:
            state = one.reshape(len(train), duration, 64)[:, 0]
            losses = []
            for j in range(1, duration):
                state = model.advance(state, torch.full((len(train),), j, dtype=torch.long))
                losses.append(F.mse_loss(state, train[:, j + 1]))
            loss = (loss + torch.stack(losses).mean()) / 2
        if arm.tangent:
            measured = (end - start) / (hours[idx, None] / model.unit)
            loss = loss + 0.1 * F.mse_loss(model.advance(start, idx, return_velocity=True), measured)
        loss.backward()
        opt.step()
        if it in (0, STEPS - 1):
            logs.append(float(loss.detach()))
    change = max(float((v.detach() - before[k]).abs().max()) for k, v in model.named_parameters())
    assert np.isfinite(logs).all() and change > 0
    return model, dict(
        steps=STEPS,
        parameters=sum(v.numel() for v in model.parameters()),
        parameter_max_delta=change,
        losses=logs,
    )


def baseline(p, role, alpha=None, archive_name=None):
    x = p["x"].numpy().astype(float)
    train, query = (x[p["split"] == r] for r in ("train", role))
    starts = np.arange(train.shape[1] - 1)
    pred = {}
    coefficients = {}
    for name in ("persistence", "stage_mean", "direct"):
        modes = []
        for is_open in (False, True):
            nodes = []
            for j in starts:
                origin = 0 if is_open else j
                a, b, q = train[:, origin], train[:, j + 1], query[:, origin]
                if name == "stage_mean":
                    v = np.broadcast_to(b.mean(0), q.shape)
                elif name == "persistence":
                    v = q
                else:
                    scale = a.std(0).clip(min=0.03)
                    ac = (a - a.mean(0)) / scale
                    w = np.linalg.solve(ac.T @ ac + alpha * np.eye(a.shape[1]), ac.T @ (b - b.mean(0)))
                    v = (q - a.mean(0)) / scale @ w + b.mean(0)
                    if archive_name:
                        for key,value in (("coef",w),("scale",scale),("source",a.mean(0)),("target",b.mean(0))):
                            coefficients[f"{key}_{origin}_{j+1}"] = value
                nodes.append(v)
            modes.append(np.stack(nodes, 1))
        pred[name] = np.stack(modes)
    if archive_name:
        np.savez_compressed(archive_name,alpha=alpha,**coefficients,**pred)
    return pred


def develop():
    datasets = panels()
    archive = os.environ.get("LCW_MODEL_ARCHIVE")
    if archive:
        archive = Path(archive) / "ode"
        archive.mkdir(parents=True,exist_ok=True)
    rounds = []
    best = neural = None
    denominators = {}
    lambdas = {}
    for name, d in datasets.items():
        dev = d["split"] == "dev"
        truth = d["x"][dev].numpy()
        scores = {}
        for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
            b = baseline(d, "dev", a,archive/f"{name}-ridge-{a:g}.npz" if archive else None)
            scores[a] = summarize(b["direct"], truth, d["donor"][dev])["mean"]
        denominators[name] = summarize(b["stage_mean"], truth, d["donor"][dev])["mean"]
        lambdas[name] = min(scores, key=scores.get)
    weights = {}
    for i in range(1, 11):
        arm, parent = candidate(i, best, neural, rounds)
        scores = {}
        normalized = []
        for name, d in datasets.items():
            tr = d["x"][d["split"] == "train"]
            dev = d["split"] == "dev"
            val = d["x"][dev]
            for seed in SEEDS:
                model, log = fit(arm, tr, d["hours"], seed)
                prediction = tensor_predictions(model,val)
                if archive:
                    np.savez_compressed(archive/f"r{i}-{name}-{seed}.npz",development=prediction)
                metric = summarize(prediction, val.numpy(), d["donor"][dev])
                key = f"{name}_{seed}"
                scores[key] = dict(**log, **metric)
                weights[f"r{i}_{key}"] = model.state_dict()
                normalized.append(metric["mean"] / denominators[name])
        score = float(np.mean(normalized))
        accept = best is None or score < rounds[best - 1]["score"]
        improve = bool(arm.network) and (neural is None or score < rounds[neural - 1]["score"])
        if accept:
            best = i
        if improve:
            neural = i
        rounds.append(
            dict(
                i=i,
                parent=parent,
                arm=asdict(arm),
                score=score,
                details=scores,
                accept=accept,
                retained=best,
                neural_retained=neural,
            )
        )
        print(f"round {i:02} {score:.6f} retained {best} neural {neural}", flush=True)
    torch.save(weights, HERE / "weights.pt")
    dump(
        "frozen.json",
        dict(
            rounds=rounds,
            chosen=best,
            neural=neural,
            alpha=lambdas,
            stage_mean_dev=denominators,
            panel_sha=sha(PANEL),
            protocol_sha=sha(HERE / "PROTOCOL.md"),
            weight_sha=sha(HERE / "weights.pt"),
        ),
    )


def test():
    p = panels()
    frozen = json.loads((HERE / "frozen.json").read_bytes())
    assert len(frozen["rounds"]) == 10 and frozen["protocol_sha"] == sha(HERE / "PROTOCOL.md")
    assert frozen["weight_sha"] == sha(HERE / "weights.pt") and frozen["panel_sha"] == sha(PANEL)
    weights = torch.load(HERE / "weights.pt", weights_only=True, map_location="cpu")
    scores = {}
    arrays = {}
    for name, d in p.items():
        sel = d["split"] == "test"
        query = d["x"][sel]
        train = d["x"][d["split"] == "train"]
        donor = d["donor"][sel]
        scores[name] = {}
        arrays[f"{name}_donor"] = donor
        arrays[f"{name}_rows"] = d["rows"][sel]
        arrays[f"{name}_observed"] = query.numpy()

        def store(tag, pred):
            arrays[f"{name}_{tag}"] = pred
            scores[name][tag] = summarize(pred, query.numpy(), donor)

        for tag, pred in baseline(d, "test", frozen["alpha"][name]).items():
            store(tag, pred)
        for rnd in frozen["rounds"]:
            i = rnd["i"]
            for seed in SEEDS:
                model = Dynamics(Arm(**rnd["arm"]), train, d["hours"])
                model.load_state_dict(weights[f"r{i}_{name}_{seed}"])
                tag = f"r{i}_{seed}"
                store(tag, tensor_predictions(model, query))
                if i in {4, 5, 8, 10, frozen["chosen"], frozen["neural"]}:
                    for label in ("unit_interval", "refined", "cross_off", "speed_off"):
                        if label == "cross_off" and model.arm.network != "joint":
                            continue
                        if label == "speed_off" and not model.arm.speed:
                            continue
                        if label == "refined" and not model.arm.network:
                            continue
                        store(tag + "_" + label, tensor_predictions(model, query, label))
    np.savez_compressed(HERE / "predictions.npz", **arrays)
    dump("held.json", dict(frozen_sha=sha(HERE / "frozen.json"), scores=scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "held"))
    args = parser.parse_args()
    (develop if args.stage == "develop" else test)()
