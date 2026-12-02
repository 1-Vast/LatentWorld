"""Evaluate recorded population trajectories and matched alternatives at each horizon."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations

import numpy as np
import torch

from src.runtime import setup
from .blocks import masked_mean
from .data import Archive, observed_rows
from .evaluation import baseline_features, _physical_sets
from .multimodal import validate_query_schema
from .training import file_hash, _physical_registry


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _rmse(pred, target, mask):
    return float(np.sqrt(np.mean((pred[mask] - target[mask]) ** 2))) if mask.any() else None


def _macro(rows, metric):
    groups = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None:
            groups[r["group"]].append(r[metric])
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None


def _audit(checkpoint, archive, data, split):
    if checkpoint["archive_hash"] != file_hash(data):
        raise ValueError("use the original trajectory fit archive with its matching schema and checkpoint")
    validate_query_schema(archive.schema(), checkpoint["schema"])
    if "endpoint_partitions" in checkpoint:
        from .training import endpoint_partitions
        from .trajectory import check_partition_role
        check_partition_role(checkpoint["endpoint_partitions"],endpoint_partitions(archive,(split,))[split],
                             split,set(checkpoint["partition_protocols"]))
    ix = archive.indices(split)
    seen_groups = set(checkpoint.get("train_groups", ())) | set(checkpoint.get("pretrain_used_groups", ()))
    seen_ids = set(checkpoint.get("train_populations", ())) | set(checkpoint.get("pretrain_used_populations", ()))
    if split == "test":
        seen_groups.update(checkpoint.get("val_groups", ()))
        seen_ids.update(checkpoint.get("val_populations", ()))
        seen_ids.update(checkpoint.get("used_populations", ()))
        seen_ids.update(checkpoint.get("endpoint_used_populations", ()))
    if seen_groups.intersection(archive.groups[ix]) or seen_ids.intersection(set(archive.sources[ix]) | set(archive.target_ids[ix])):
        raise ValueError("checkpoint used a held-out trajectory group or population")
    current = _physical_sets(_physical_registry(archive, ix))
    registries = [checkpoint.get("pretrain_physical_identity_registry", {})]
    if split == "test":
        registries.append(checkpoint.get("physical_identity_registry", {}))
    for registry in registries:
        past = _physical_sets(registry)
        if any(current[k] & past[k] for k in current):
            raise ValueError("checkpoint used a held-out physical sample, donor or section")


def _ridge_predictions(train, query, alpha):
    x = np.stack([r["features"] for r in train])
    q = np.stack([r["features"] for r in query])
    center, scale = x.mean(0), x.std(0).clip(min=1e-5)
    x, q = (x-center)/scale, (q-center)/scale
    y = np.stack([r["truth"]-r["start_rna"] for r in train])
    mask = np.stack([r["panel"] for r in train])
    pred = np.full((len(query), y.shape[1]), np.nan)
    # Different measured panels may identify different sets of output genes.
    patterns, ix = np.unique(mask.T, axis=0, return_inverse=True)
    for k, keep in enumerate(patterns):
        if not keep.any():
            continue
        cols = np.flatnonzero(ix==k)
        u = x[keep]; v = y[keep][:, cols]
        z, target = u-u.mean(0), v-v.mean(0)
        if len(z) < z.shape[1]:
            coef = z.T @ np.linalg.solve(z@z.T + alpha*np.eye(len(z)), target)
        else:
            coef = np.linalg.solve(z.T@z + alpha*np.eye(z.shape[1]), z.T@target)
        pred[:,cols] = (q-u.mean(0))@coef+v.mean(0)
    return pred + np.stack([r["start_rna"] for r in query])


def _direct(train, val, test):
    if not train or not val:
        return None
    best = None
    for alpha in (.1, 1., 10., 100.):
        pred = _ridge_predictions(train, val, alpha)
        scores = [dict(group=r["group"], loss=_rmse(p,r["truth"],r["panel"]))
                  for r,p in zip(val,pred) if np.isfinite(p[r["panel"]]).all()]
        score = _macro(scores, "loss")
        if score is not None and (best is None or score < best[0]):
            best = score, alpha
    if best is None:
        return None
    for r,p in zip(test,_ridge_predictions(train,test,best[1])):
        if np.isfinite(p[r["panel"]]).all():
            r["direct"] = _rmse(p,r["truth"],r["panel"])
            r["direct_vector"] = p
            r["direct_matched_open"] = r["open"]
    return best[1]


def _scores_by_horizon(rows):
    metrics = ("open","restart","persistence","direct","direct_matched_open","swap","swap_matched_open")
    return {k:{"group_macro_rmse":_macro(rows,k), "paths":sum(r.get(k) is not None for r in rows),
               "groups":len({r["group"] for r in rows if r.get(k) is not None})} for k in metrics}


def _branch_scores(rows):
    comparable = defaultdict(list)
    for r in rows:
        # All records start at the same protocol stage. Match every actual
        # interval, measured background and originating population.
        if all(t is not None for t in r["durations"]):
            comparable[r["start_id"],r["group"],r["backgrounds"],r["durations"],r["start_signature"]].append(r)
    pairs = []
    for candidates in comparable.values():
        for a,b in combinations(candidates,2):
            if a["schedule"]==b["schedule"] or a["target_id"]==b["target_id"]:
                continue
            panel = a["panel"] & b["panel"]
            if not panel.any():
                continue
            diff = a["truth"]-b["truth"]
            pair = {"group":a["group"],"open":_rmse(a["prediction"]-b["prediction"],diff,panel),
                    "zero":_rmse(np.zeros_like(diff),diff,panel)}
            if "direct_vector" in a and "direct_vector" in b:
                pair["direct"] = _rmse(a["direct_vector"]-b["direct_vector"],diff,panel)
            pairs.append(pair)
    return dict(pairs=len(pairs), groups=len({r["group"] for r in pairs}), direct_pairs=sum("direct" in r for r in pairs),
                **{k:_macro(pairs,k) for k in ("open","zero","direct")})


@torch.no_grad()
def evaluate_rollout(checkpoint, data, device="cpu", seed=7, cap=64, split="test"):
    """Score prefixes of measured trajectories. Predictors see origin and recorded protocol only."""
    from .trajectory import load_stepper, paths
    if split not in ("val","test") or cap < 1:
        raise ValueError("rollout evaluation needs a held-out split and positive cell cap")
    device = setup(seed,device)
    model, cp, stats = load_stepper(checkpoint,device)
    archive = Archive(data,"endpoint")
    _audit(cp,archive,data,split)
    model.eval()
    world, d = model.world, archive.data

    def batch(i):
        # Repeated appearances of a biological starting population use the same
        # capped source sample, including across its alternative schedules.
        digest = sha256((str(seed)+"/"+str(archive.sources[i])).encode()).digest()
        return archive.batch([i],stats,device,cap,np.random.default_rng(int.from_bytes(digest[:8],"big")))

    def readout(state):
        return _numpy(masked_mean(world.decode(state["z"]),state["valid"]))[0]

    def collect(role, forecast):
        by = defaultdict(list)
        visited = set()
        for indices in paths(archive,role):
            first = indices[0]
            origin_batch = batch(first)
            src = origin_batch["source"]
            init = world.initial_state(src)
            x = masked_mean(src["x"],src["valid"])
            var = masked_mean((src["x"]-x[:,None]).square(),src["valid"])
            features = [_numpy(t)[0] for t in (baseline_features(origin_batch,action=False),var,world.state_mean(init))]
            origin_clock = ()
            if "source_time_hours" in src:
                t0 = float(src["source_time_hours"].item())
                origin_clock = (t0 if np.isfinite(t0) else None,)
                features.append(np.array([np.isfinite(t0), np.log1p(t0/24) if np.isfinite(t0) else 0.]))
            # Exact sampled inputs identify comparable branch origins. IDs and
            # these signatures are used for matching only and never by a model.
            sig = sha256()
            for name in ("x","observed","valid","context","context_mask","coords","coord_valid","source_time_hours"):
                if name in src:
                    sig.update(_numpy(src[name]).tobytes())
            background_inputs = (*origin_clock, *(_numpy(src[k]).tobytes() for k in ("context","context_mask") if k in src))
            panel0 = _numpy(src["observed"].any(1))[0]
            z0 = world.state_mean(init)
            current = init
            schedule, durations, backgrounds = [], [], []
            for h,i in enumerate(indices,1):
                edge = origin_batch if h==1 else batch(i)
                obs, condition = edge["source"], edge["condition"]
                event = obs["event"]
                dt = obs.get("elapsed_hours")
                t = None if dt is None else float(dt.item())
                descriptor = _numpy(baseline_features(edge,source=False))[0]
                features.extend((descriptor, np.eye(4)[int(event.item())],np.array([t is not None,np.log1p(t or 0.)])))
                durations.append(t); backgrounds.append(str(d["background_id"][i]))
                schedule.append((int(event.item()),str(d["condition_id"][i]),descriptor.tobytes()))
                mask = observed_rows(d,"target",i)[d["target_valid"][i]][0]
                raw = d["target_x"][i,d["target_valid"][i]][:,mask]
                truth = np.zeros_like(stats.mean); truth[mask] = (raw.mean(0)-stats.mean[mask])/stats.std[mask]
                r = dict(group=str(archive.groups[first]),trajectory=str(d["trajectory_id"][first]),horizon=h,
                         start_id=str(archive.sources[first]),target_id=str(archive.target_ids[i]),start_signature=sig.digest(),
                         durations=tuple(durations),schedule=tuple(schedule),backgrounds=tuple(backgrounds),context=background_inputs,
                         panel=panel0 & mask,features=np.concatenate(features).astype(float),truth=truth,start_rna=_numpy(x)[0])
                if forecast:
                    a,ref = model.action(condition),model.reference(condition)
                    kw = dict(event=event,elapsed_hours=dt,source_kind=archive.source_kind if h==1 else "pretreatment")
                    r.update(before=current,change=world.state_mean(current)-z0,args=(a,ref),kwargs=kw)
                    current = world.step(current,a,ref,**kw)
                    prediction = readout(current)
                    restart = prediction if h==1 else readout(world.step(world.initial_state(obs),a,ref,**kw))
                    r.update(prediction=prediction,open=_rmse(prediction,truth,r["panel"]),
                             restart=_rmse(restart,truth,r["panel"]),persistence=_rmse(r["start_rna"],truth,r["panel"]))
                # Alternative schedules often share an identical measured
                # prefix. Keep its training label and score only once.
                key = (r["start_id"],r["start_signature"],tuple(archive.target_ids[indices[:h]]),
                       r["durations"],r["schedule"],r["backgrounds"])
                if key not in visited:
                    visited.add(key)
                    by[h].append(r)
        return by

    train, val, held = collect("train",False), collect("val",False), collect(split,True)
    output, details = {}, []
    for h, rows in held.items():
        alpha = _direct(train[h],val[h],rows)
        strata = defaultdict(list)
        for r in rows:
            strata[r["schedule"], r["durations"], r["backgrounds"], r["context"], r["panel"].tobytes()].append(r)
        if h>1:
            for group in strata.values():
                for j,r in enumerate(group):
                    donor = next((o for o in group[j+1:]+group[:j] if o["start_id"]!=r["start_id"]),None)
                    if donor is None:
                        continue
                    before = r["before"]
                    z = before["z"]+(donor["change"]-r["change"])[:,None]
                    swapped = {**before,"z":z.masked_fill(~before["valid"][...,None],0)}
                    pred = readout(world.step(swapped,*r["args"],**r["kwargs"]))
                    r["swap"] = _rmse(pred,r["truth"],r["panel"])
                    r["swap_matched_open"] = r["open"]
        output[str(h)] = dict(scores=_scores_by_horizon(rows), direct_alpha=alpha, branches=_branch_scores(rows))
        for r in rows:
            details.append({k:r[k] for k in ("group","trajectory","horizon","open","direct","restart","persistence","swap") if k in r})
    return dict(split=split, units="population mean, training-standardized RNA", horizons=output, rows=details,
                aggregation="RMSE on shared measured genes, equal trajectories within each group and equal groups",
                swap="exchange only prior population-mean latent displacement, holding own start and within-population deviations",
                direct="train-only whole-sequence ridge per horizon, held-out validation selects alpha")
