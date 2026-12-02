"""Ten chronological architecture comparisons on real, held-donor population RNA."""
from dataclasses import asdict, dataclass, replace
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.world.config import WorldConfig
from src.world.encoder import GeneEncoder
from src.world.model import LatentWorld
from src.world.compact import CompactPopulationPredictor

PANEL = HERE.parents[1] / "2026-12-02-staged-world/drug/development-input.npz"
SEEDS = (19, 43)
STEPS = 100
DIM = 16
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def panels():
    out = {}
    with np.load(PANEL, allow_pickle=False) as d:
        for name, prefix in (("Cuomo", "cu_"), ("Jerber", "je_")):
            x = d[prefix + "mean"].copy()
            counts = d[prefix + ("cells" if name == "Cuomo" else "counts")]
            valid = (counts >= 10).all(1) & np.isfinite(x).all((1, 2))
            donors = d[prefix + "donor"]
            if name == "Cuomo":
                groups = d["cu_experiment"]
                eligible = valid & (d["cu_split"] == "train")
                test = valid & (d["cu_split"] == "test")
                held = sorted(set(groups[eligible]), key=lambda k: hashlib.sha256(k.encode()).digest())[
                    :3
                ]
                dev = eligible & np.isin(groups, held)
                days = (0, 1, 2, 3)
            else:
                groups = donors.copy()
                donors = np.array([k.split("-")[1].split("_")[0] for k in groups])
                test = valid & (d["je_unit"] == "pool1")
                eligible = valid & (d["je_unit"] == "pool10") & ~np.isin(groups, groups[test])
                dev = eligible & np.array([hashlib.sha256(k.encode()).digest()[0] < 52 for k in groups])
                days = (11, 30, 52)
            rows = np.flatnonzero(eligible | test)
            expr = x[rows]
            expr = (expr - expr.mean(-1, keepdims=True)) / expr.std(-1, keepdims=True).clip(min=1e-8)
            out[name] = dict(
                x=torch.tensor(expr, dtype=torch.float32),
                donor=donors[rows],
                group=groups[rows],
                rows=rows,
                split=np.where(test[rows], "test", np.where(dev[rows], "dev", "train")),
                hours=torch.tensor(np.diff(days) * 24, dtype=torch.float32),
            )
    tests = set.union(*[set(d["donor"][d["split"] == "test"]) for d in out.values()])
    devs = set.union(*[set(d["donor"][d["split"] == "dev"]) for d in out.values()]) - tests
    for d in out.values():
        d["split"][(d["split"] == "train") & np.isin(d["donor"], list(tests | devs))] = "omit"
        d["split"][(d["split"] == "dev") & np.isin(d["donor"], list(tests))] = "omit"
    sets = [
        set.union(*[set(d["donor"][d["split"] == s]) for d in out.values()])
        for s in ("train", "dev", "test")
    ]
    assert list(map(len, sets)) == [102, 40, 24] and not (
        sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]
    )
    return out


@dataclass(frozen=True)
class Arm:
    family: str = "linear"
    nonlinear: bool = False
    multistep: bool = False
    velocity: bool = False
    anchor: bool = False
    shrink: bool = False


def candidate(i, parent):
    if i <= 3:
        return Arm(("linear", "mlp", "attention")[i - 1])
    if i == 7 or i == 8:
        return Arm("native", multistep=i == 8, velocity=i == 8)
    return replace(
        parent, **{{4: "nonlinear", 5: "multistep", 6: "velocity", 9: "anchor", 10: "shrink"}[i]: True}
    )


def count(parameters):
    return sum(p.numel() for p in parameters)


class Predictor(nn.Module):
    def __init__(self, arm, train_x, phase_means=True):
        super().__init__()
        self.arm = arm
        self.register_buffer("center", train_x.mean(0) if phase_means else torch.zeros_like(train_x[0]))
        history = (train_x - self.center).reshape(-1, 64)
        cfg = WorldConfig.small(
            64,
            groups=8,
            width=16,
            latent=DIM,
            heads=2,
            encoder_depth=1,
            context_depth=1,
            flow_depth=1,
            decoder_depth=1,
            action_dim=4,
            slots=2,
            anchor_programs=True,
            latent_noise=0.0,
            modality_dropout=0.0,
        )
        if arm.family == "native":
            self.world = LatentWorld(cfg)
            self.world.requires_grad_(False)
            self.world.encoder.requires_grad_(True)
            self.world.transition.requires_grad_(True)
            if not hasattr(self.world, "step"):
                raise RuntimeError("Production state stepping API required")
        else:
            if arm.family == "linear":
                self.encoder = nn.Linear(64, DIM, bias=False)
                with torch.no_grad():
                    self.encoder.weight.copy_(torch.linalg.svd(history, full_matrices=False)[2][:DIM])
            elif arm.family == "attention":
                self.encoder = GeneEncoder(cfg)
            else:
                target = count(GeneEncoder(cfg).parameters())
                hidden = max(1, round((target - DIM) / (64 + 1 + DIM)))
                self.encoder = nn.Sequential(nn.Linear(64, hidden), nn.GELU(), nn.Linear(hidden, DIM))
            self.change = nn.Linear(DIM + 1, DIM)
            nn.init.zeros_(self.change.weight)
            nn.init.zeros_(self.change.bias)
            if arm.nonlinear:
                self.residual = nn.Sequential(nn.Linear(DIM + 1, 24), nn.GELU(), nn.Linear(24, DIM))
                nn.init.zeros_(self.residual[-1].weight)
                nn.init.zeros_(self.residual[-1].bias)
        if arm.shrink:
            self.gain = nn.Parameter(torch.tensor(0.0))
        self.decoder = nn.Linear(DIM, 64)
        # Train-only RNA moments and ridge reconstruction initialize all three encoder types equally.
        with torch.no_grad():
            z = self.raw(history)
            self.register_buffer("zmean", z.mean(0))
            self.register_buffer("zscale", z.std(0).clamp_min(0.015))
            if arm.family == "native":
                self.world.latent_mean.copy_(self.zmean)
                self.world.latent_std.copy_(self.zscale)
                self.world.calibrated.fill_(True)
            q = (z - self.zmean) / self.zscale
            y = history - history.mean(0)
            b = torch.linalg.solve(q.T @ q + 0.04 * len(q) * torch.eye(DIM), q.T @ y)
            self.decoder.weight.copy_(b.T)
            self.decoder.bias.copy_(history.mean(0))

    def raw(self, x):
        if self.arm.family == "native":
            return self.world.encode(self.cloud(x))[:, 0]
        if self.arm.family == "attention":
            cloud = self.cloud(x)
            return self.encoder(cloud["x"], cloud["observed"])[0][:, 0]
        return self.encoder(x)

    @staticmethod
    def cloud(x):
        value = x[:, None, :]
        return dict(
            x=value,
            observed=torch.ones_like(value, dtype=torch.bool),
            valid=torch.ones(value.shape[:2], dtype=torch.bool),
        )

    def start(self, x, stage):
        centered = x - self.center[stage]
        if self.arm.family == "native":
            state = self.world.initial_state(self.cloud(centered))
        else:
            state = {"z": ((self.raw(centered) - self.zmean) / self.zscale)[:, None, :]}
        if self.arm.anchor:
            state["anchor"] = centered - self.decoder(state["z"][:, 0])
        return state

    def step(self, state, hours):
        z = state["z"]
        if self.arm.family == "native":
            a = z.new_zeros((len(z), 1, 4))
            nxt = self.world.step(
                state,
                a,
                a,
                elapsed_hours=hours,
                event=torch.zeros_like(hours, dtype=torch.long),
                source_kind="pretreatment",
            )
        else:
            v = torch.cat([z[:, 0], torch.log1p(hours[:, None]) / 6], dim=-1)
            delta = self.change(v)
            if self.arm.nonlinear:
                delta = delta + self.residual(v)
            nxt = {**state, "z": z + delta[:, None]}
        if self.arm.shrink:
            nxt = {**nxt, "z": z + self.gain.sigmoid() * (nxt["z"] - z)}
        return nxt

    def output(self, state, stage):
        return self.center[stage] + self.decoder(state["z"][:, 0]) + state.get("anchor", 0.0)

    def paths(self, x, hours, free=True):
        b, stages, _ = x.shape
        index = torch.arange(stages - 1).repeat(b)
        starts = self.start(x[:, :-1].reshape(-1, 64), index)
        one = self.output(self.step(starts, hours[index]), index + 1).reshape(b, stages - 1, 64)
        if not free:
            return one, None
        state = self.start(x[:, 0], 0)
        path = []
        for j, t in enumerate(hours):
            state = self.step(state, t.expand(b))
            path.append(self.output(state, j + 1))
        return one, torch.stack(path, dim=1)


def metrics(pred, truth, groups):
    errors = np.sqrt(np.mean((pred - truth) ** 2, axis=-1, dtype=np.float64))
    by = {str(g): errors[groups == g].mean(0).tolist() for g in np.unique(groups)}
    return dict(by_group=by, per_horizon=np.mean(list(by.values()), axis=0).tolist())


def evaluate(model, panel, role):
    mask = panel["split"] == role
    x = panel["x"][mask]
    with torch.no_grad():
        one, free = model.paths(x, panel["hours"])
    y = x[:, 1:].numpy()
    preds = {"one": one.numpy(), "open": free.numpy()}
    scores = {m: metrics(p, y, panel["group"][mask]) for m, p in preds.items()}
    scores["score"] = float(np.mean([np.mean(scores[k]["per_horizon"]) for k in preds]))
    return scores, preds


def fit(panel, arm, seed, role, *, steps=STEPS, lr=0.003, phase_means=True, return_model=False):
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    hist = panel["x"][panel["split"] == "train"]
    model = Predictor(arm, hist, phase_means=phase_means)
    init = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    optim = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.001
    )
    g = torch.Generator().manual_seed(9000 + seed)
    loss_log = []
    h = panel["hours"]
    touched = set()
    for i in range(steps):
        x = hist[torch.randint(0, len(hist), (24,), generator=g)]
        one, free = model.paths(x, h, arm.multistep or arm.velocity)
        loss = (one - x[:, 1:]).square().mean()
        if arm.multistep:
            loss = loss + 0.5 * (free - x[:, 1:]).square().mean()
        if arm.velocity:
            rate = (h.mean() / h[1:])[None, :, None]
            residual = (free[:, 1:] - free[:, :-1]) - (x[:, 2:] - x[:, 1:-1])
            loss = loss + 0.25 * (residual * rate).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        if i == 0:
            touched.update(k for k, p in model.named_parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        if i in (0, steps - 1):
            loss_log.append(float(loss.detach()))
    updates = {}
    active = 0
    for name, p in model.named_parameters():
        if name not in init:
            continue
        diff = float((p.detach() - init[name]).abs().max())
        if name in touched:
            active += p.numel()
        component = (
            "attention"
            if ".attn." in name
            else ("encoder" if "encoder" in name else "decoder" if "decoder" in name else "transition")
        )
        updates[component] = max(updates.get(component, 0), diff)
    assert updates["encoder"] > 0 and updates["transition"] > 0 and updates["decoder"] > 0
    if arm.family in ("attention", "native"):
        assert updates["attention"] > 0
    scores, preds = evaluate(model.eval(), panel, role)
    scores["fit"] = dict(
        allocated=count(model.parameters()),
        gradient_parameters=active,
        updates=updates,
        first_last_batch_loss=loss_log,
        seconds=round(time.perf_counter() - t0, 4),
    )
    return (scores, preds, model) if return_model else (scores, preds)


def ridge(x, y, q, alpha):
    m = x.mean(0)
    scale = x.std(0).clip(min=0.03)
    x0 = (x - m) / scale
    b = np.linalg.solve(x0.T @ x0 + len(x) * alpha * np.eye(x.shape[1]), x0.T @ (y - y.mean(0)))
    return y.mean(0) + (q - m) / scale @ b


def references(panel):
    tr = panel["split"] == "train"
    te = panel["split"] == "test"
    x = panel["x"].numpy().astype(float)
    means = x[tr].mean(0)
    truth = x[te, 1:]
    groups = panel["group"][te]
    nstage = x.shape[1] - 1
    donors = panel["donor"][tr]
    fold = np.array([int.from_bytes(hashlib.sha256(d.encode()).digest()[:2], "big") % 3 for d in donors])
    preds = {}
    lambdas = {}
    for mode in ("one", "open"):
        starts = [j if mode == "one" else 0 for j in range(nstage)]
        for method in ("carry", "stage_mean", "mean_shift", "direct_ridge"):
            hs = []
            for j, k in enumerate(starts):
                xs = x[tr, k]
                y = x[tr, j + 1]
                q = x[te, k]
                if method == "carry":
                    p = q
                if method == "stage_mean":
                    p = np.broadcast_to(means[j + 1], q.shape)
                if method == "mean_shift":
                    p = q + means[j + 1] - means[k]
                if method == "direct_ridge":

                    def risk(lam):
                        return np.mean(
                            [
                                np.mean(
                                    (
                                        ridge(xs[fold != g], y[fold != g], xs[fold == g], lam)
                                        - y[fold == g]
                                    )
                                    ** 2
                                )
                                for g in np.unique(fold)
                            ]
                        )

                    lam = min((0.03, 0.3, 3.0, 30.0), key=risk)
                    p = ridge(xs, y, q, lam)
                    lambdas[mode + str(j + 1)] = lam
                hs.append(p)
            preds[mode + "_" + method] = np.stack(hs, axis=1)
    return {k: metrics(v, truth, groups) for k, v in preds.items()}, preds, lambdas


def main(stage):
    pp = panels()
    if stage == "develop":
        parent = Arm()
        best = float("inf")
        ledger = []
        for i in range(1, 11):
            arm = candidate(i, parent)
            scores = {
                name: {str(seed): fit(d, arm, seed, "dev")[0] for seed in SEEDS}
                for name, d in pp.items()
            }
            score = float(np.mean([v["score"] for ds in scores.values() for v in ds.values()]))
            keep = score < best
            ledger.append(
                dict(
                    i=i,
                    parent=asdict(parent),
                    candidate=asdict(arm),
                    accept=bool(keep),
                    dev=score,
                    arrays=scores,
                )
            )
            if keep:
                parent, best = arm, score
            print(i, "dev", round(score, 6), keep, flush=True)
            write(
                "development.json",
                dict(
                    protocol=file_hash(HERE / "PROTOCOL.md"),
                    panel=file_hash(PANEL),
                    rounds=ledger,
                    selected=asdict(parent),
                ),
            )
    else:
        dev = json.loads((HERE / "development.json").read_text())
        assert len(dev["rounds"]) == 10 and dev["protocol"] == file_hash(HERE / "PROTOCOL.md")
        scores = {}
        arrays = {}
        keysets = {}
        lambdas = {}
        for name, d in pp.items():
            scores[name] = {}
            te = d["split"] == "test"
            arrays[name + "_target"] = d["x"][te, 1:].numpy()
            arrays[name + "_groups"] = d["group"][te]
            arrays[name + "_rows"] = d["rows"][te]
            keysets[name] = {s: d["rows"][d["split"] == s].tolist() for s in ("train", "dev", "test")}
            baselines, preds, lambdas[name] = references(d)
            scores[name]["references"] = baselines
            for key, val in preds.items():
                arrays[name + "_" + key] = val.astype(np.float32)
            for row in dev["rounds"]:
                arm = Arm(**row["candidate"])
                i = row["i"]
                runs = {}
                for seed in SEEDS:
                    summary, pred = fit(d, arm, seed, "test")
                    if arm == Arm(multistep=True, shrink=True):
                        with np.load(PANEL, allow_pickle=False) as panel:
                            genes = panel["genes"].tolist()
                        public = CompactPopulationPredictor.fit(
                            d["x"][d["split"] == "train"],
                            d["hours"],
                            feature_names=genes,
                            rank=DIM,
                            seed=seed,
                        )
                        replay = public.predict(d["x"][te, 0], d["hours"], feature_names=genes).numpy()
                        deviation = float(np.max(np.abs(replay - pred["open"])))
                        assert deviation < 2e-4
                        summary["public_comparator_max_abs"] = deviation
                    runs[str(seed)] = summary
                    for key, val in pred.items():
                        arrays[f"{name}_r{i}_{seed}_" + key] = val
                scores[name][str(i)] = runs
                print(
                    name, i, "test", round(np.mean([v["score"] for v in runs.values()]), 6), flush=True
                )
        write(
            "test.json",
            dict(
                development=file_hash(HERE / "development.json"),
                splits=keysets,
                scores=scores,
                direct_penalties=lambdas,
            ),
        )
        np.savez_compressed(HERE / "predictions.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "test"])
    main(parser.parse_args().stage)
