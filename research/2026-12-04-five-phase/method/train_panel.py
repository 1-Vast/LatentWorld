"""Train and replay native, optional low-rank, or matched MLP population worlds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from branch_world import branch_losses, build_world
from src.world.config import WorldConfig
from src.world.model import decoded_rna_mean


class Panel:
    def __init__(self, path, split, device, *, labels):
        with np.load(path, allow_pickle=False) as data:
            ids = data["population_id"].astype(str)
            assignment = data["split"].astype(str)
            protocols = data["protocol"]
            if ids.ndim != 1 or assignment.shape != ids.shape or protocols.shape != ids.shape:
                raise ValueError("a population ID, split and protocol are required per row")
            if not np.issubdtype(protocols.dtype, np.integer):
                raise ValueError("protocol must contain integer schedule indices")
            if len(set(zip(ids, protocols))) != len(ids) or len(set(zip(ids, assignment))) != len(set(ids)):
                raise ValueError("repeated population/protocol or biological identity crosses splits")
            idx = np.flatnonzero(assignment == split)
            if not len(idx):
                raise ValueError(f"empty split {split!r}")
            self.ids, self.protocol = ids[idx], protocols[idx]
            self.genes = data["gene_names"].astype(str).tolist()
            self.features = data["action_features"].astype(str).tolist()
            if len(set(self.genes)) != len(self.genes) or len(set(self.features)) != len(self.features):
                raise ValueError("gene and action feature names must be unique")
            self.x = torch.as_tensor(data["source"][idx], device=device, dtype=torch.float32)
            self.observed = self.x.isfinite()
            self.valid = self.observed.any(-1)
            if self.x.ndim != 3 or self.x.shape[-1] != len(self.genes) or not self.valid.any(1).all() or self.x.isinf().any():
                raise ValueError("source must be [population, cells, named genes] with finite or NaN values")
            actions, refs = data["actions"], data["references"]
            hours, events = data["hours"], data["events"]
            if (actions.ndim != 4 or actions.shape != refs.shape or hours.shape != actions.shape[:3]
                    or events.shape != hours.shape or actions.shape[3] != len(self.features)
                    or not all(actions.shape) or not np.isfinite(actions).all() or not np.isfinite(refs).all()
                    or np.isinf(hours).any() or (hours < 0).any()
                    or not np.issubdtype(events.dtype, np.integer) or not np.isin(events, [0, 1, 2, 3]).all()):
                raise ValueError("invalid actions, references, durations or event codes")
            if self.protocol.min() < 0 or self.protocol.max() >= len(actions):
                raise ValueError("protocol index outside schedule table")
            self.steps, self.arms = actions.shape[1:3]
            self.y = None
            if labels:
                if data["target"].shape != (len(ids), self.steps, self.arms, len(self.genes)):
                    raise ValueError("target must be [population, horizon, arm, gene]")
                self.y = torch.as_tensor(data["target"][idx], device=device, dtype=torch.float32)
                if self.y.isinf().any():
                    raise ValueError("missing target RNA must be NaN")
            self.paths = {}
            for p in np.unique(self.protocol):
                plan = []
                for arm in range(self.arms):
                    segments = []
                    for h in range(self.steps):
                        hours_h = hours[p, h, arm]
                        segments.append((tuple(actions[p,h,arm].tolist()), tuple(refs[p,h,arm].tolist()),
                                         None if np.isnan(hours_h) else float(hours_h), int(events[p,h,arm])))
                    plan.append(tuple(segments))
                self.paths[p] = plan

    def source_scale(self):
        n = self.observed.sum((0, 1))
        values = self.x.nan_to_num()
        mean = values.sum((0, 1)) / n.clamp_min(1)
        dev = (values - mean).masked_fill(~self.observed, 0)
        scale = (dev.square().sum((0, 1)) / n.clamp_min(1)).sqrt().clamp_min(0.1)
        return mean, torch.where(n > 0, scale, 1.)


def shared_target(values):
    """Merge copies of the same observed prefix without counting it twice."""
    observed = values.isfinite()
    high = values.masked_fill(~observed, -torch.inf).amax(1)
    low = values.masked_fill(~observed, torch.inf).amin(1)
    if (high > low).any():
        raise ValueError("conflicting targets for the same population and protocol prefix")
    return high.masked_fill(~observed.any(1), float("nan"))


def forward_panel(world, panel, mean, scale, comparison):
    """Each distinct prefix is encoded/predicted once. Target access is scoring-only."""
    predictions = panel.x.new_empty((len(panel.ids), panel.steps, panel.arms, len(mean)))
    sums = {k: mean.new_zeros(()) for k in ("state", "branch", "interaction")}
    counts = {k: torch.zeros((), device=mean.device, dtype=torch.long) for k in sums}
    for protocol, paths in panel.paths.items():
        idx = np.flatnonzero(panel.protocol == protocol)
        observed = panel.observed[idx]
        source = {"x": ((panel.x[idx].nan_to_num() - mean) / scale).masked_fill(~observed, 0),
                  "observed": observed, "valid": panel.valid[idx]}
        states = {(): world.initial_state(source)}
        for h in range(panel.steps):
            shared = defaultdict(list)
            for a, path in enumerate(paths):
                shared[path[:h+1]].append(a)
            comparable = defaultdict(list)
            for prefix, arms in shared.items():
                action, ref, hours, event = prefix[-1]
                def token(values):
                    return mean.new_tensor(values).expand(len(idx), 1, -1)
                st = world.step(states[prefix[:-1]], token(action), token(ref),
                                elapsed_hours=None if hours is None else mean.new_full((len(idx),), hours),
                                event=torch.full((len(idx),), event, device=mean.device, dtype=torch.long))
                states[prefix] = st
                pred = decoded_rna_mean(world, st) * scale + mean
                for arm in arms:
                    predictions[idx,h,arm] = pred
                if panel.y is not None:
                    truth = shared_target(panel.y[idx,h][:,arms])
                    past = prefix[:-1] if comparison == "siblings" else ()
                    key = (past, tuple((s[1],s[2]) for s in prefix))
                    comparable[key].append((pred, truth))
            for rows in comparable.values():
                pred, truth = (torch.stack(items, dim=1) for items in zip(*rows))
                losses, ns = branch_losses(pred, truth)
                for k in sums:
                    sums[k] = sums[k] + losses[k] * ns[k]
                    counts[k] = counts[k] + ns[k]
    return predictions, {k: sums[k] / counts[k].clamp_min(1) for k in sums}, counts


def run(args):
    save = args.checkpoint
    fitting = args.command == "fit"
    scoring = args.command != "predict"
    data = Panel(args.panel, args.split, args.device, labels=scoring)
    if fitting:
        if args.steps < 1 or not np.isfinite([args.branch, args.interaction]).all() or min(args.branch,args.interaction)<0:
            raise ValueError("positive training budget and finite nonnegative loss weights required")
        torch.manual_seed(args.seed)
        if args.config:
            config = WorldConfig(**json.loads(Path(args.config).read_text(encoding="utf-8")))
        else:
            config = WorldConfig.small(len(data.genes), action_dim=len(data.features))
        if config.genes != len(data.genes) or config.action_dim != len(data.features):
            raise ValueError("config dimensions incompatible with panel")
        checkpoint = dict(format="branch-panel-v1", config=config.to_dict(), operator=args.operator, rank=args.rank,
                          comparison=args.comparison, branch=args.branch, interaction=args.interaction, seed=args.seed,
                          steps=args.steps, train_population=sorted(set(data.ids.tolist())), gene_names=data.genes,
                          action_features=data.features)
        world = build_world(config,args.operator,args.rank).to(args.device)
        mean, scale = data.source_scale()
        opt = torch.optim.AdamW(world.parameters(), lr=.001)
        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)
            _, losses, counts = forward_panel(world, data, mean, scale, args.comparison)
            if counts["state"] == 0:
                raise ValueError("training split has no observed endpoint")
            (losses["state"] + args.branch*losses["branch"] + args.interaction*losses["interaction"]).backward()
            torch.nn.utils.clip_grad_norm_(world.parameters(),2.)
            opt.step()
        checkpoint.update(weights=world.state_dict(), mean=mean, scale=scale)
        torch.save(checkpoint, save)
    else:
        checkpoint = torch.load(save, map_location=args.device, weights_only=True)
        if checkpoint["format"] != "branch-panel-v1" or data.genes != checkpoint["gene_names"] or data.features != checkpoint["action_features"]:
            raise ValueError("checkpoint schema or ordered feature names differ")
        if scoring and set(data.ids).intersection(checkpoint["train_population"]):
            raise ValueError("evaluation includes training populations")
        config = WorldConfig(**checkpoint["config"])
        world = build_world(config,checkpoint["operator"],checkpoint["rank"]).to(args.device)
        world.load_state_dict(checkpoint["weights"], strict=True)
        mean, scale = checkpoint["mean"], checkpoint["scale"]
    world.eval()
    with torch.no_grad():
        pred, losses, counts = forward_panel(world,data,mean,scale,checkpoint["comparison"])
    if args.predictions:
        np.savez_compressed(args.predictions, prediction=pred.cpu().numpy(), population_id=data.ids,
                            gene_names=data.genes, protocol=data.protocol)
    metrics = {k: {"count": int(counts[k]), "rmse": float(losses[k].sqrt()) if counts[k] else None} for k in counts}
    print(json.dumps({"command":args.command,"split":args.split,"populations":len(set(data.ids)),
                      "operator":checkpoint["operator"],"metrics":metrics if scoring else None},allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command",required=True)
    for name in ("fit", "evaluate", "predict"):
        p = cmds.add_parser(name)
        p.add_argument("panel", type=Path)
        p.add_argument("checkpoint", type=Path)
        p.add_argument("--device", default="cpu")
        p.add_argument("--split", default="train" if name == "fit" else "test")
        p.add_argument("--predictions", type=Path, required=name == "predict")
        if name == "fit":
            p.add_argument("--steps", type=int, default=100)
            p.add_argument("--seed", type=int, default=71)
            p.add_argument("--config", type=Path)
            p.add_argument("--operator", choices=("native","lowrank","mlp"),default="native")
            p.add_argument("--rank",type=int,default=3)
            p.add_argument("--branch",type=float,default=0.)
            p.add_argument("--interaction",type=float,default=0.)
            p.add_argument("--comparison",choices=("siblings","paths"),default="siblings")
    run(parser.parse_args())
