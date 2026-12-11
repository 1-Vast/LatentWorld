"""A population RNA reference plus a reusable, schedule-conditioned residual state."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    rank: int = 6
    ridge: float = 0.75
    gain: float = 0.75
    robust: float = 0.0
    scale_power: float = 0.25
    scale_floor: float = 0.2
    carry: float = 0.1
    arm_feature: float = 1.0
    horizon_feature: float = 1.0
    stage_feature: float = 1.0
    mid_basis: float = 0.6
    end_basis: float = 0.35
    long_weight: float = 1.0
    paired_weight: float = 1.0
    soft_clip: float = 0.0
    whiten: float = 0.0
    robust_fit: float = 0.0
    contrast_weight: float = 0.2
    tail_shrink: float = 0.0
    early_weight: float = 1.0
    source_count: float = 0.0
    target_count: float = 0.0
    crossfit: float = 0.0
    curvature: float = 0.0
    contrast_basis: float = 0.0


def location(x, robust):
    mean = x.mean(0)
    if not robust:
        return mean
    point = mean.copy()
    for _ in range(256):
        weight = 1.0 / np.maximum(np.linalg.norm(x - point, axis=1), 1e-10)
        new = np.average(x, axis=0, weights=weight)
        if np.max(np.abs(new - point)) < 1e-9:
            point = new
            break
        point = new
    return (1.0 - robust) * mean + robust * point


def centers(x, mid, end, robust):
    origin = location(x[:, 0], robust)
    reference = [np.stack([origin, origin])]
    for rows, columns in [(mid, (1, 2)), (end, (3, 4))]:
        a, b = (x[rows, column] for column in columns)
        avg = location((a + b) * 0.5, robust)
        half = 0.5 * location(a - b, robust)
        reference.append(np.stack([avg + half, avg - half]))
    return np.stack(reference)


@dataclass(frozen=True)
class State:
    latent: np.ndarray
    hour: int
    arm: int | None


class World:
    def __init__(self, config, arrays):
        self.config = config
        self.arrays = arrays

    def encode(self, rna, stage, arm):
        a = self.arrays
        return ((rna - a["reference"][stage, arm]) / a["scale"]) @ a["basis"] / a["latent_scale"]

    def initial_state(self, origin_rna, genes=None):
        a = self.arrays
        x = np.asarray(origin_rna, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(a["genes"]) or not np.isfinite(x).all():
            raise ValueError("Expected finite [population, gene] origin RNA in the fitted expression units")
        if genes is not None and not np.array_equal(np.asarray(genes), a["genes"]):
            raise ValueError("RNA gene names or ordering differ from the fitted panel")
        return State(self.encode(x, 0, 0), 48, None)

    def features(self, z, arm, hour, elapsed):
        c, a = self.config, self.arrays
        z = z / np.sqrt(1 + c.soft_clip * (z / a["typical"]) ** 2)
        sign = (-1, 1)[arm]
        stage = c.stage_feature * (hour - 48) / 48
        horizon = c.horizon_feature * (elapsed - 48) / 48
        arm_z = c.arm_feature * sign * z
        blocks = [z, arm_z, stage*z, stage*arm_z, horizon*z, horizon*arm_z]
        if c.curvature:
            curve = c.curvature * z * np.abs(z) / a["typical"]
            blocks.extend([curve, sign*curve])
        return np.concatenate(blocks, axis=1)

    def step(self, state, arm, elapsed_hours):
        if arm not in (0, 1) or (state.hour, elapsed_hours) not in ((48, 48), (96, 48), (48, 96)):
            raise ValueError("Supported schedules start on D2 or D4 and advance to D4 or D6")
        if state.arm is not None and state.arm != arm:
            raise ValueError("This model was fitted to continuing arms only")
        c, a = self.config, self.arrays
        dynamic = self.features(state.latent, arm, state.hour, elapsed_hours) @ a["weight"]
        z = c.gain * a["tail"] * (dynamic + c.carry * state.latent)
        return State(z, state.hour + int(elapsed_hours), arm)

    def decode(self, state):
        a = self.arrays
        stage = {48: 0, 96: 1, 144: 2}[state.hour]
        ref = a["reference"][stage, state.arm or 0]
        return ref + ((state.latent * a["latent_scale"]) @ a["basis"].T) * a["scale"]

    def rollout(self, origin_rna, arm, intervals=(48, 48), genes=None):
        state = self.initial_state(origin_rna, genes)
        for duration in intervals:
            state = self.step(state, arm, duration)
        return self.decode(state)

    def save(self, path):
        np.savez_compressed(path, config=np.array(json.dumps(asdict(self.config))), **self.arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(Config(**json.loads(str(f["config"]))), {k: f[k] for k in f.files if k != "config"})


def fit(x, counts, genes, arms, cfg, *, augmentation=True):
    """All preprocessing, reference states and operator fits only see the supplied clones."""
    mid = (counts[:, 1:3] > 0).all(1)
    end = (counts[:, 3:5] > 0).all(1)
    ref = centers(x, mid, end, cfg.robust)
    sd = x[:, 0].std(0)
    floor = max(np.median(sd), 1e-4)
    scale = (np.sqrt(sd**2 + (cfg.scale_floor * floor)**2) / floor) ** cfg.scale_power
    origin = (x[:, 0] - ref[0, 0]) / scale
    matrices = [origin / np.sqrt(len(origin))]
    for ok, cols, stage, strength in [(mid, (1, 2), 1, cfg.mid_basis), (end, (3, 4), 2, cfg.end_basis)]:
        residual = (x[ok][:, cols] - ref[stage]) / scale
        matrices.append(residual.reshape(-1, len(genes)) * np.sqrt(strength/(2*ok.sum())))
        if cfg.contrast_basis:
            matrices.append((residual[:, 0] - residual[:, 1]) * np.sqrt(cfg.contrast_basis/ok.sum()))
    _, eig, axes = np.linalg.svd(np.concatenate(matrices), full_matrices=False)
    basis = axes[:cfg.rank].T
    latent_scale = np.maximum(eig[:cfg.rank]/eig[0], 1e-5)**cfg.whiten
    typical = np.maximum((origin @ basis / latent_scale).std(0), 1e-4)
    tail = (eig[:cfg.rank]/eig[0]) ** cfg.tail_shrink
    model = World(cfg, dict(genes=genes, arms=arms, reference=ref, scale=scale, basis=basis,
                            latent_scale=latent_scale, typical=typical, tail=tail))
    designs, labels = [], []
    def add(source, dest, ns, nt, stage, duration, group_weight):
        features, targets, weights = [], [], []
        for arm in (0, 1):
            z = model.encode(source[:, arm], stage, arm)
            target = model.encode(dest[:, arm], stage + duration//48, arm) - cfg.carry*z
            feature = model.features(z, arm, 48*(stage+1), duration)
            source_factor = (ns[:, arm] / (1 + ns[:, arm])) ** cfg.source_count
            target_factor = (nt[:, arm] / (1 + nt[:, arm])) ** cfg.target_count
            size = np.sqrt((target**2).mean(axis=1))
            robust = 1 / (1 + cfg.robust_fit*size / max(np.median(size), 1e-5))
            weights.append(source_factor * target_factor * robust)
            features.append(feature)
            targets.append(target)
        def append(feature, target, weight, strength):
            w = np.sqrt(strength*weight/weight.sum())[:, None]
            designs.append(feature*w)
            labels.append(target*w)
        for arm in (0, 1):
            append(features[arm], targets[arm], weights[arm], group_weight/2)
        append(features[0]-features[1], targets[0]-targets[1], np.sqrt(weights[0]*weights[1]),
               cfg.contrast_weight*group_weight)
    origins = np.repeat(x[:, 0:1], 2, axis=1)
    nc = np.repeat(counts[:, 0:1], 2, axis=1)
    both = mid & end
    add(origins[mid], x[mid, 1:3], nc[mid], counts[mid, 1:3], 0, 48, cfg.early_weight)
    add(origins[end], x[end, 3:5], nc[end], counts[end, 3:5], 0, 96, cfg.long_weight)
    add(x[both, 1:3], x[both, 3:5], counts[both, 1:3], counts[both, 3:5], 1, 48, cfg.paired_weight)
    if cfg.crossfit and augmentation:
        # Alternate within each availability stratum; no target from a held training clone enters its teacher.
        split = np.zeros(len(x), int)
        for key in np.unique(2*mid + end):
            mask = (2*mid + end) == key
            split[mask] = np.arange(mask.sum()) % 2
        predicted = np.zeros_like(origins)
        for k in (0, 1):
            train, held = split != k, (split == k) & end
            teacher = fit(x[train], counts[train], genes, arms, cfg, augmentation=False)
            for arm in (0, 1):
                predicted[held, arm] = teacher.rollout(x[held, 0], arm, (48,))
        add(predicted[end], x[end, 3:5], nc[end], counts[end, 3:5], 1, 48, cfg.crossfit)
    design, y = np.concatenate(designs), np.concatenate(labels)
    gram = design.T @ design
    penalty = cfg.ridge * max(np.trace(gram) / len(gram), 1e-10)
    model.arrays["weight"] = np.linalg.solve(gram + penalty*np.eye(len(gram)), design.T @ y)
    return model


def predict_cli():
    import argparse
    p = argparse.ArgumentParser(description="Predict held populations with one saved fold operator.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="NPZ containing origin [n,g] and genes [g]")
    p.add_argument("--arm", type=int, choices=[0, 1], required=True)
    p.add_argument("--hours", type=int, nargs="+", choices=[48, 96], default=[48, 48])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model = World.load(args.weights)
    with np.load(args.input, allow_pickle=False) as data:
        prediction = model.rollout(data["origin"], args.arm, args.hours, data["genes"])
    np.savez_compressed(args.out, prediction=prediction, genes=model.arrays["genes"],
                        hour=48 + sum(args.hours), arm=model.arrays["arms"][args.arm])


if __name__ == "__main__":
    predict_cli()
