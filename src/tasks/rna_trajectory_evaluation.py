"""Evaluate recorded population trajectories and matched alternatives at each horizon."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations

import numpy as np
import torch

from src.runtime import setup
from src.world.blocks import masked_mean
from src.world.data import Archive, observed_rows
from src.tasks.rna_evaluation import baseline_features, _physical_sets
from src.tasks.rna_prediction import decoded_rna_mean
from src.world.encoder import validate_query_schema
from src.world.training import file_hash, _physical_registry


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
        from src.world.training import endpoint_partitions
        from src.world.trajectory import check_partition_role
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
        r["direct_vector"] = p
        if np.isfinite(p[r["panel"]]).all():
            r["direct"] = _rmse(p,r["truth"],r["panel"])
            r["direct_matched_open"] = r["open"]
    return best[1]


def _metric_summary(rows, metric, value_name):
    eligible = [r for r in rows if r.get(metric) is not None]
    return {value_name:_macro(eligible,metric), "paths":len(eligible),
            "origins":len({r["start_id"] for r in eligible}), "groups":len({r["group"] for r in eligible})}


def _scores_by_horizon(rows):
    metrics = ("open","restart","persistence","direct","direct_matched_open","swap","swap_matched_open",
               "skip_first_specific","skip_first_matched_open")
    return {k:_metric_summary(rows,k,"group_macro_rmse") for k in metrics}


def _measured_population(d, side, i, stats):
    valid = d[side+"_valid"][i]
    panel = observed_rows(d,side,i)[valid][0]  # Endpoint archives require a uniform panel within each cloud.
    raw = d[side+"_x"][i,valid][:,panel]
    mean = np.zeros_like(stats.mean)
    mean[panel] = (raw.mean(0)-stats.mean[panel])/stats.std[panel]
    return mean, panel


_DYNAMICS_METRICS = ("start_rmse","endpoint_rmse","displacement_rmse","direction_cosine","amplitude_ratio")


def _observed_dynamics(decoded_start, decoded_end, measured_start, measured_end, panel):
    scores = dict.fromkeys(_DYNAMICS_METRICS)
    scores["genes"] = int(panel.sum())
    if panel.any():
        start, end, left, right = (a[panel].astype(float,copy=False) for a in
                                   (decoded_start,decoded_end,measured_start,measured_end))
        predicted, observed = end-start, right-left
        amplitude, reference = np.linalg.norm(predicted), np.linalg.norm(observed)
        scores.update(start_rmse=float(np.sqrt(np.mean((start-left)**2))),
                      endpoint_rmse=float(np.sqrt(np.mean((end-right)**2))),
                      displacement_rmse=float(np.sqrt(np.mean((predicted-observed)**2))))
        if reference:
            scores["amplitude_ratio"] = float(amplitude/reference)
            if amplitude:
                scores["direction_cosine"] = float(np.clip(predicted @ observed/(amplitude*reference),-1.,1.))
    return scores


def _first_references(first_steps):
    """Each distinct origin votes once within group, then each training group votes once."""
    changes = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in first_steps:
        key = row["first_key"]
        origin = (key,row["group"],row["start_id"],row["start_signature"])
        if origin not in seen:
            seen.add(origin)
            changes[key][row["group"]].append(row["first_change"])
    return {key:(torch.stack([torch.stack(group).mean(0) for group in groups.values()]).mean(0),len(groups))
            for key,groups in changes.items()}


def _branch_pairs(rows):
    comparable = defaultdict(list)
    for r in rows:
        # All records start at the same protocol stage. Match every actual
        # interval, measured background and originating population.
        if all(t is not None for t in r["durations"]):
            comparable[r["start_id"],r["group"],r["backgrounds"],r["durations"],r["start_signature"]].append(r)
    for candidates in comparable.values():
        for a,b in combinations(candidates,2):
            if a["schedule"]==b["schedule"] or a["target_id"]==b["target_id"]:
                continue
            panel = a["panel"] & b["panel"]
            if panel.any():
                # The sign of a measured contrast must agree across groups
                # even when their archive rows are stored in a different order.
                if b["schedule"] < a["schedule"]:
                    a,b = b,a
                key = (a["backgrounds"],a["origin_clock"],a["durations"],a["schedule"],b["schedule"])
                yield key,a,b,panel


def _rotate_latent_increment(origin, state):
    """Rotate accumulated per-member increments without changing the population mean."""
    valid = state["valid"]
    z = state["z"].clone()
    for i, mask in enumerate(valid):
        increment = state["z"][i, mask] - origin["z"][i, mask]
        z[i, mask] = origin["z"][i, mask] + increment.roll(1, dims=0)
    return {**state, "z": z}


def _increment_rotation_scores(rows):
    levels = [(r["group"], r["prediction"], r["rotated_vector"], r.get("direct_vector"), r["truth"], r["panel"])
              for r in rows if "rotated_vector" in r]
    protocols = defaultdict(list)
    for key, a, b, panel in _branch_pairs(rows):
        if (a["schedule"][:-1] != b["schedule"][:-1]
                or "rotated_vector" not in a or "rotated_vector" not in b):
            continue
        direct = (a["direct_vector"] - b["direct_vector"]
                  if "direct_vector" in a and "direct_vector" in b else None)
        protocols[key].append((a["group"], a["prediction"]-b["prediction"],
                               a["rotated_vector"]-b["rotated_vector"], direct, a["truth"]-b["truth"], panel))

    def summarize(records):
        groups = defaultdict(list)
        for group, own, rotated, direct, truth, panel in records:
            if panel.any():
                groups[group].append(dict(open=_rmse(own,truth,panel), rotated=_rmse(rotated,truth,panel),
                                          prediction_shift=_rmse(rotated,own,panel),
                                          direct=_rmse(direct,truth,panel)
                                          if direct is not None and np.isfinite(direct[panel]).all() else None))
        by_group = []
        for group, values in sorted(groups.items()):
            delta = np.mean([r["rotated"]-r["open"] for r in values])
            matched = [r for r in values if r["direct"] is not None]
            by_group.append(dict(group=group, observations=len(values), open_rmse=float(np.mean([r["open"] for r in values])),
                                 rotated_rmse=float(np.mean([r["rotated"] for r in values])), rotation_rmse_gain=float(delta),
                                 prediction_shift_rmse=float(np.mean([r["prediction_shift"] for r in values])),
                                 direct_matched_observations=len(matched),
                                 direct_rmse_gain=float(np.mean([r["direct"]-r["open"] for r in matched])) if matched else None))
        gains = [r["rotation_rmse_gain"] for r in by_group]
        return dict(groups=len(gains), improved_groups=sum(g>0 for g in gains),
                    rotation_rmse_gain=float(np.mean(gains)) if gains else None,
                    worst_leave_one_group_out_gain=(sum(gains)-max(gains))/(len(gains)-1) if len(gains)>1 else None,
                    by_group=by_group)

    by_protocol = [
        dict(backgrounds=backgrounds, origin_clock=clock, elapsed_hours=hours,
             schedules=[[(event, condition, sha256(descriptor).hexdigest()) for event, condition, descriptor in schedule]
                        for schedule in (left, right)], **summarize(records))
        for (backgrounds, clock, hours, left, right), records in protocols.items()
    ]
    branch = summarize(record for records in protocols.values() for record in records)
    return dict(endpoint=summarize(levels), shared_prefix_branch=branch, by_protocol=by_protocol)


def _training_contrasts(train, needed):
    grouped = defaultdict(lambda: defaultdict(list))
    for key,a,b,panel in _branch_pairs(train):
        if key not in needed:
            continue
        contrast = np.ma.array(a["truth"]-b["truth"], mask=~panel, dtype=float)
        grouped[key][a["group"]].append(contrast)
    references = {}
    for key,groups in grouped.items():
        # Replicates and reused origins do not give a group extra votes.
        means = np.ma.stack([np.ma.stack(v).mean(0) for v in groups.values()])
        references[key] = (means.mean(0).filled(np.nan), ~np.ma.getmaskarray(means), groups)
    return references


def _calibrate_common(train, development, *, leave_group_out):
    """Select a single multiplier per horizon by equal-group development RMSE."""
    branches = list(_branch_pairs(development))
    references = _training_contrasts(train, {key for key,_,_,_ in branches})
    grid = np.linspace(0., 1., 11)
    errors = defaultdict(list)
    loo = {}
    for key,a,b,panel in branches:
        if key not in references:
            continue
        mean, support, grouped = references[key]
        if leave_group_out:
            # All origins and replicate arms of this group leave the reference together.
            cache_key = (key,a["group"])
            if cache_key not in loo:
                own = np.ma.stack(grouped[a["group"]]).mean(0)
                count = support.sum(0)
                remain = count - (~np.ma.getmaskarray(own))
                total = np.nan_to_num(mean) * count - own.filled(0.)
                loo[cache_key] = np.divide(total, remain, out=np.full_like(mean,np.nan), where=remain>0)
            mean = loo[cache_key]
        use = panel & np.isfinite(mean)
        if use.any():
            truth = (a["truth"]-b["truth"])[use]
            delta = grid[:,None]*mean[use] - truth
            errors[a["group"]].append(np.sqrt(np.mean(delta**2,axis=1)))
    coefficient = None
    if errors:
        score = np.mean([np.mean(group,axis=0) for group in errors.values()],axis=0)
        coefficient = float(grid[np.argmin(score)])
    return dict(coefficient=coefficient,calibration_pairs=sum(map(len,errors.values())),
                calibration_groups=len(errors),source="train_leave_group_out" if leave_group_out else "val")


def _geometric_median(contrasts, weights):
    """Minimize the weighted sum of Euclidean distances to complete contrasts."""
    points = np.asarray(contrasts, dtype=float)
    weights = np.asarray(weights, dtype=float)
    # Start at a weighted coordinate median to avoid a distant outlier setting the scale of the first step.
    scale = np.max(np.abs(points)) or 1.
    points = points / scale
    weights = weights / weights.sum()
    order = np.argsort(points, axis=0)
    cumulative = np.cumsum(weights[order], axis=0)
    coords = np.arange(points.shape[1])
    lower = order[(cumulative >= .5).argmax(0), coords]
    upper = order[(cumulative > .5).argmax(0), coords]
    center = (points[lower, coords] + points[upper, coords]) / 2
    for _ in range(512):
        delta = points - center
        distances = np.hypot.reduce(delta, axis=1)
        other = distances > 0
        if not other.any():
            break
        d = distances[other]
        direction = weights[other] @ (delta[other] / d[:, None])
        magnitude = np.linalg.norm(direction)
        coincident = weights[~other].sum()
        # Modified Weiszfeld update, including the subgradient at a training point.
        if magnitude <= coincident + 1e-12:
            break
        near = d.min()
        shift = direction * ((1 - coincident / magnitude) * near / (weights[other] @ (near / d)))
        updated = center + shift
        if np.array_equal(updated, center):
            break
        center = updated
    else:
        # Convergence can be slow near an observed contrast that minimizes
        # the objective. Keep the better of that contrast and the last iterate.
        distances = np.hypot.reduce(points-center, axis=1)
        nearest = points[distances.argmin()]
        if weights @ np.hypot.reduce(points-nearest, axis=1) < weights @ distances:
            center = nearest
    return center * scale


def _complete_contrast_median(groups, panel):
    contrasts, weights = [], []
    count = 0
    for pairs in groups.values():
        complete = [p.data[panel] for p in pairs if not p.mask[panel].any() and np.isfinite(p.data[panel]).all()]
        if complete:
            count += 1
            contrasts.extend(complete)
            weights.extend([1 / len(complete)] * len(complete))
    return (_geometric_median(contrasts, weights) if count else None), count


def _branch_comparisons(rows, *, residual):
    comparisons = {}
    for method in ("open","direct","predicted_state_swap","measured_restart","train_geometric_median",
                   "skip_first_specific","shrunk_common"):
        matched = [r for r in rows if r.get(method) is not None]
        opened,score = _macro(matched,"open"),_macro(matched,method)
        comparison = dict(pairs=len(matched), groups=len({r["group"] for r in matched}),
                          origins=len({r["start_id"] for r in matched}),
                          open_rmse=opened, method_rmse=score, method_minus_open=None if score is None else score-opened)
        if residual:
            common = _macro(matched,"observed_residual_rms")
            comparison.update(train_mean_rmse=common, method_minus_train_mean=None if score is None else score-common)
        comparisons[method] = comparison
    return comparisons


def _score_branch_pairs(branches, train, swap_prediction, coefficient):
    references = _training_contrasts(train,{k for k,_,_,_ in branches}) if branches else {}
    medians = {}
    peers = defaultdict(list)
    for key,a,b,panel in branches:
        if len(a["schedule"]) > 1:
            peers[key,a["context"],a["panel"].tobytes(),b["panel"].tobytes()].append((a,b))
    pairs,rows = [],[]
    for key,a,b,panel in branches:
        first_difference = next(i for i,(left,right) in enumerate(zip(a["schedule"],b["schedule"]),1) if left != right)
        same_prestep = len(a["schedule"]) > 1 and a["prestep_id"] == b["prestep_id"]
        row = dict(group=a["group"], start_id=a["start_id"], trajectories=[a["trajectory"],b["trajectory"]],
                   target_ids=[a["target_id"],b["target_id"]], measured_genes=int(panel.sum()),
                   first_differing_step=first_difference, shared_prefix_steps=first_difference-1,
                   shared_recorded_prestep_id=a["prestep_id"] if same_prestep else None,
                   supported_genes=0, training_groups=0, swap_groups=0,
                   train_geometric_median=None, geometric_median_training_groups=0)
        rows.append(row)
        truth = a["truth"] - b["truth"]
        prediction = a["prediction"] - b["prediction"]
        raw = dict(group=a["group"], start_id=a["start_id"], open=_rmse(prediction,truth,panel),zero=_rmse(np.zeros_like(truth),truth,panel))
        pairs.append(raw)
        # Compare every computable control even on cold schedules with no
        # training reference. Compare it a second time on reference support.
        panels = [(raw,panel,[])]
        if key not in references:
            row["status"] = "no_matching_training_contrast"
        else:
            mean, support, groups = references[key]
            median_key = (key, panel.tobytes())
            if median_key not in medians:
                medians[median_key] = _complete_contrast_median(groups, panel)
            median, count = medians[median_key]
            row["geometric_median_training_groups"] = count
            if count:
                raw["train_geometric_median"] = row["train_geometric_median"] = float(
                    np.sqrt(np.mean((truth[panel] - median) ** 2)))
            use = panel & np.isfinite(mean)
            if use.any():
                row.update(status="scored", supported_genes=int(use.sum()), training_groups=int(support[:,use].any(1).sum()),
                           min_training_groups_per_gene=int(support[:,use].sum(0).min()),
                           train_mean_contrast_rms=float(np.sqrt(np.square(mean[use]).mean())),
                           observed_residual_rms=_rmse(truth,mean,use), predicted_residual_rms=_rmse(prediction,mean,use),
                           open=_rmse(prediction,truth,use))
                if coefficient is not None:
                    row["shrunk_common"] = _rmse(coefficient*mean,truth,use)
                    if np.array_equal(use,panel):
                        raw["shrunk_common"] = row["shrunk_common"]
                panels.append((row,use,[]))
            else:
                row["status"] = "no_shared_training_genes"
        for method,field in (("direct","direct_vector"),("measured_restart","restart_vector"),
                             ("skip_first_specific","skip_first_vector")):
            if field in a and field in b:
                estimate = a[field] - b[field]
                for scores,mask,_ in panels:
                    if np.isfinite(estimate[mask]).all():
                        scores[method] = _rmse(estimate,truth,mask)
        # Preserve the original uncentered direct baseline's endpoint coverage.
        if "direct" not in a or "direct" not in b:
            raw.pop("direct",None)
        wrong_groups = set()
        for other_a,other_b in peers[key,a["context"],a["panel"].tobytes(),b["panel"].tobytes()]:
            if other_a["group"] != a["group"]:
                # The same wrong origin supplies both predicted prestep displacements.
                estimate = swap_prediction(a,other_a) - swap_prediction(b,other_b)
                wrong_groups.add(other_a["group"])
                for _,mask,wrong in panels:
                    wrong.append(dict(group=other_a["group"], loss=_rmse(estimate,truth,mask)))
        for scores,_,wrong in panels:
            scores["predicted_state_swap"] = _macro(wrong,"loss")
        row["swap_groups"] = len(wrong_groups)

    return pairs,dict(unit="group_id", comparisons=_branch_comparisons(rows,residual=True), rows=rows)


def _raw_branch_summary(pairs):
    return dict(pairs=len(pairs), groups=len({r["group"] for r in pairs}), direct_pairs=sum("direct" in r for r in pairs),
                **{k:_macro(pairs,k) for k in ("open","zero","direct")}, controls=_branch_comparisons(pairs,residual=False))


def _population_interaction(branches):
    """Score between-group differences in the same measured two-schedule contrast."""
    matched = defaultdict(lambda: defaultdict(list))
    for key,a,b,panel in branches:
        contrast = np.stack([a[field] - b[field] for field in ("truth","prediction")])
        if not np.isfinite(contrast[:,panel]).all():
            raise ValueError("nonfinite observed or predicted branch contrast on a measured gene")
        masked = np.ma.array(contrast, mask=np.broadcast_to(~panel,contrast.shape))
        observation = (a["group"],a["start_id"],a["target_id"],b["target_id"])
        matched[key,a["context"]][observation].append(masked)

    scores = defaultdict(list)
    comparisons = 0
    protocols = 0
    for target_pairs in matched.values():
        origins = defaultdict(list)
        for (group,origin,_,_),copies in target_pairs.items():
            origins[group,origin].append(np.ma.stack(copies).mean(0))
        groups = defaultdict(list)
        for (group,_),contrasts in origins.items():
            groups[group].append(np.ma.stack(contrasts).mean(0))
        means = {g:np.ma.stack(values).mean(0) for g,values in groups.items()}
        peers = {}
        for (g,left),(h,right) in combinations(means.items(),2):
            delta = left - right
            truth,prediction = delta
            if not truth.count():
                continue
            errors = [float(np.sqrt(np.ma.mean(x*x))) for x in (prediction-truth,truth)]
            for group in (g,h):
                if group not in peers:
                    peers[group] = np.zeros(3)
                peers[group] += (*errors,1)
            comparisons += 1
        protocols += bool(peers)
        for g,total in peers.items():
            scores[g].append(total[:2]/total[2])
    opened,zero = (np.mean([np.mean(v,axis=0) for v in scores.values()],axis=0).tolist()
                   if scores else (None,None))
    return dict(groups=len(scores), protocols=protocols, group_pair_protocols=comparisons,
                open_rmse=opened, zero_interaction_rmse=zero)


def _branch_scores(rows, train, swap_prediction, coefficient=None, *, full_panel_controls=None):
    branches = list(_branch_pairs(rows))
    pairs,residual = _score_branch_pairs(branches,train,swap_prediction,coefficient)
    if full_panel_controls is not None:
        for (_, a, b, _), scores in zip(branches, pairs):
            full_panel_controls[a["group"], a["trajectory"], b["trajectory"]] = scores
    # A pair that differed earlier tests whole schedules. Only the matched
    # nonempty prefix isolates changing the final recorded action.
    selected = [i for i,(_,a,_,_) in enumerate(branches)
                if 1 < len(a["schedule"]) == residual["rows"][i]["first_differing_step"]]
    final_rows = [residual["rows"][i] for i in selected]
    interaction = _population_interaction(branches)
    final_interaction = (interaction if len(selected)==len(branches)
                         else _population_interaction([branches[i] for i in selected]))
    final_action = _raw_branch_summary([pairs[i] for i in selected])
    final_action.update(shared_recorded_prestep_pairs=sum(r["shared_recorded_prestep_id"] is not None for r in final_rows),
                        comparisons=_branch_comparisons(final_rows,residual=True),
                        population_interaction=final_interaction)
    return dict(**_raw_branch_summary(pairs), residual=residual, last_action_after_shared_prefix=final_action,
                population_interaction=interaction,
                candidate_paths=len(rows), candidate_groups=len({r["group"] for r in rows}))


def _measured_restart_control(rows, replay, full_panel_controls=None):
    """Swap complete measured prestep populations; score both readouts on identical targets."""
    pools = defaultdict(dict)
    predictions = {}
    for r in rows:
        if "restart_key" not in r:
            continue
        obs = (r["group"], r["prestep_id"])
        pools[r["restart_key"]].setdefault(obs, r)
        predictions[r["restart_key"], obs, r["schedule"][-1]] = r["restart_vector"]

    def response(donor, recipient):
        key = (donor["restart_key"], (donor["group"], donor["prestep_id"]), recipient["schedule"][-1])
        if key not in predictions:
            predictions[key] = replay(donor, recipient)
        return predictions[key]

    def score(a, b=None):
        key = a.get("restart_key")
        if key is None:
            return
        if b is not None and (key != b.get("restart_key") or a["prestep_id"] != b["prestep_id"]):
            return
        panel, truth, own = a["panel"], a["truth"], a["restart_vector"]
        excluded = {a["prestep_id"], a["target_id"]}
        excluded_samples = set(a["restart_samples"])
        if b is not None:
            panel = panel & b["panel"]
            truth = truth - b["truth"]
            own = own - b["restart_vector"]
            excluded.add(b["target_id"])
            excluded_samples.update(b["restart_samples"])
        if not panel.any():
            return
        losses = []
        for (group, obs), donor in pools[key].items():
            if group == a["group"] or obs in excluded or donor["restart_sample"] in excluded_samples:
                continue
            value = response(donor, a)
            if b is not None:
                value = value - response(donor, b)
            losses.append(dict(group=group, error=_rmse(value, truth, panel)))
        if losses:
            record = dict(group=a["group"], trajectory=a["trajectory"], alternative=None if b is None else b["trajectory"],
                        prestep_id=a["prestep_id"], donor_observations=len(losses),
                        donor_groups=len({r["group"] for r in losses}), genes=int(panel.sum()),
                        own=_rmse(own, truth, panel), swapped=_macro(losses, "error"))
            controls = a if b is None else (full_panel_controls or {}).get(
                (a["group"], a["trajectory"], b["trajectory"]), {})
            record["matched_methods"] = dict(open=controls.get("open"), direct=controls.get("direct"),
                skip_first_specific=controls.get("skip_first_specific"),
                predicted_state_swap=controls.get("independent_swap" if b is None else "predicted_state_swap"),
                measured_restart=record["own"], measured_state_swap=record["swapped"])
            return record

    def summary(records):
        candidates = list(records)
        scored = [r for r in candidates if r is not None]
        shared = [dict(group=r["group"], **r["matched_methods"]) for r in scored
                  if all(v is not None for v in r["matched_methods"].values())]
        methods = ("open", "direct", "skip_first_specific", "predicted_state_swap", "measured_restart", "measured_state_swap")
        return dict(candidates=len(candidates), eligible=len(scored), groups=len({r["group"] for r in scored}),
                    own_rmse=_macro(scored, "own"), swapped_rmse=_macro(scored, "swapped"), rows=scored,
                    all_methods_matched=dict(eligible=len(shared), groups=len({r["group"] for r in shared}),
                                             group_macro_rmse={k:_macro(shared, k) for k in methods}))

    endpoints = summary(score(r) for r in rows)
    branches = summary(score(a, b) for _, a, b, _ in _branch_pairs(rows)
                       if a["schedule"][:-1] == b["schedule"][:-1])
    return dict(endpoints=endpoints, last_action_after_shared_measured_state=branches)


@torch.no_grad()
def evaluate_rollout(checkpoint, data, device="cpu", seed=7, cap=64, split="test"):
    """Score prefixes of measured trajectories. Predictors see origin and recorded protocol only."""
    from src.world.trajectory import load_stepper, paths
    if split not in ("val","test") or cap < 1:
        raise ValueError("rollout evaluation needs a held-out split and positive cell cap")
    device = setup(seed,device)
    model, cp, stats = load_stepper(checkpoint,device)
    archive = Archive(data,"endpoint")
    _audit(cp,archive,data,split)
    model.eval()
    world, d = model.world, archive.data
    for field in ("evaluation_plate_id", "evaluation_arm_id"):
        if field in d and (d[field].shape != (archive.n,) or d[field].dtype.kind != "U"):
            raise ValueError(f"{field} must have one text value per trajectory edge")
    if "evaluation_arm_id" in d and "evaluation_plate_id" not in d:
        raise ValueError("evaluation_arm_id needs an explicit evaluation_plate_id")

    def batch(i):
        # Repeated appearances of a biological starting population use the same
        # capped source sample, including across its alternative schedules.
        digest = sha256((str(seed)+"/"+str(archive.sources[i])).encode()).digest()
        edge = archive.batch([i],stats,device,cap,np.random.default_rng(int.from_bytes(digest[:8],"big")))
        source = edge["source"]
        if "context" in source:
            # Signatures and protocol matching must see the same covariates as the encoder.
            source["context"] = source["context"].masked_fill(~source["context_mask"],0)
        return edge

    def readout(state):
        return _numpy(decoded_rna_mean(world,state))[0]

    def swap_prediction(recipient, donor):
        before = recipient["before"]
        z = before["z"]+(donor["change"]-recipient["change"])[:,None]
        swapped = {**before,"z":z.masked_fill(~before["valid"][...,None],0)}
        return readout(world.step(swapped,*recipient["args"],**recipient["kwargs"]))

    def replay_measured(donor, recipient):
        return readout(world.step(donor["restart_state"], *recipient["args"], **recipient["kwargs"]))

    def sample_id(side, i):
        if side+"_sample_id" in d and str(d[side+"_sample_id"][i]):
            datasets = d.get(side+"_dataset_id", d.get("study_id"))
            return (str(datasets[i]) if datasets is not None else None, str(d[side+"_sample_id"][i]))

    def collect(role, forecast, first_references=None):
        by = defaultdict(list)
        visited = set()
        observed_strata = {}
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
            if forecast:
                measured_origin, origin_panel = _measured_population(d,"source",first,stats)
                decoded_origin = previous_prediction = readout(init)
            skipped = None
            first_groups = 0
            schedule, durations, backgrounds, observed_contexts = [], [], [], []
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
                if forecast:
                    observed_contexts.append(tuple(_numpy(obs[k]).tobytes() for k in
                                                   ("source_time_hours","context","context_mask") if k in obs))
                truth, mask = _measured_population(d,"target",i,stats)
                r = dict(group=str(archive.groups[first]),trajectory=str(d["trajectory_id"][first]),horizon=h,
                         start_id=str(archive.sources[first]),target_id=str(archive.target_ids[i]),start_signature=sig.digest(),
                         durations=tuple(durations),schedule=tuple(schedule),backgrounds=tuple(backgrounds),context=background_inputs,
                         origin_clock=origin_clock,prestep_id=str(archive.sources[i]),
                         panel=panel0 & mask,features=np.concatenate(features).astype(float),truth=truth,start_rna=_numpy(x)[0])
                if forecast or (role=="train" and h==1):
                    a,ref = model.action(condition),model.reference(condition)
                    kw = dict(event=event,elapsed_hours=dt,source_kind=archive.source_kind if h==1 else "pretreatment")
                    if forecast:
                        r.update(before=current,change=world.state_mean(current)-z0,args=(a,ref),kwargs=kw)
                        if h>1 and int(current["valid"].sum())>1:
                            rotated = _rotate_latent_increment(init,current)
                            r["rotated_vector"] = readout(world.step(rotated,a,ref,**kw))
                    current = world.step(current,a,ref,**kw)
                    if h==1:
                        key = (backgrounds[0],background_inputs,t,schedule[0],panel0.tobytes())
                        if role=="train":
                            r.update(first_key=key,first_change=world.state_mean(current)-z0)
                        elif first_references is not None and t is not None and key in first_references:
                            displacement, first_groups = first_references[key]
                            # Keep the advanced clock but reset every cell to its own origin plus the common change.
                            z = (init["z"] + displacement[:,None]).masked_fill(~init["valid"][...,None],0)
                            skipped = {**current,"z":z}
                    elif skipped is not None:
                        skipped = world.step(skipped,a,ref,**kw)
                        r["skip_first_vector"] = readout(skipped)
                        r["skip_first_specific"] = _rmse(r["skip_first_vector"],truth,r["panel"])
                if forecast:
                    prediction = readout(current)
                    cumulative = _observed_dynamics(decoded_origin,prediction,measured_origin,truth,origin_panel & mask)
                    interval = cumulative
                    if h > 1:
                        left, left_panel = _measured_population(d,"source",i,stats)
                        interval = _observed_dynamics(previous_prediction,prediction,left,truth,left_panel & mask)
                    r["observed_dynamics"] = dict(interval=interval, from_origin=cumulative)
                    previous_prediction = prediction
                    measured = world.initial_state(obs) if h>1 else None
                    restart = prediction if h==1 else readout(world.step(measured,a,ref,**kw))
                    r.update(prediction=prediction,open=_rmse(prediction,truth,r["panel"]),
                             restart=_rmse(restart,truth,r["panel"]),
                             persistence=_rmse(r["start_rna"],truth,r["panel"]))
                    if h>1:
                        r["restart_vector"] = restart
                        r["first_reference_groups"] = first_groups
                        if all(v is not None and np.isfinite(v) for v in durations):
                            geometry = tuple(_numpy(obs[k]).tobytes() for k in ("coords","coord_valid") if k in obs)
                            r["restart_key"] = (tuple(schedule[:-1]), tuple(durations), tuple(backgrounds),
                                                tuple(observed_contexts), panel0.tobytes(),
                                                _numpy(obs["observed"].any(1)).tobytes(), geometry)
                            r["restart_state"] = measured
                            r["restart_sample"] = sample_id("source", i)
                            r["restart_samples"] = {v for v in (r["restart_sample"],sample_id("target", i)) if v is not None}
                        if r.get("skip_first_specific") is not None:
                            r["skip_first_matched_open"] = r["open"]
                # Alternative schedules often share an identical measured
                # prefix. Keep its training label and score only once.
                key = (r["start_id"],r["start_signature"],tuple(archive.target_ids[indices[:h]]),
                       r["durations"],r["schedule"],r["backgrounds"])
                if h == 1 and forecast and "evaluation_plate_id" in d:
                    r["plate"] = str(d["evaluation_plate_id"][i])
                    r["evaluation_arm"] = str(d["evaluation_arm_id"][i]) if "evaluation_arm_id" in d else None
                    stratum = (r["plate"], r["evaluation_arm"])
                    if observed_strata.setdefault(key, stratum) != stratum:
                        raise ValueError("conflicting evaluation strata for the same first observation")
                if key not in visited:
                    visited.add(key)
                    by[h].append(r)
        return by

    train = collect("train",False)
    held = collect(split,True,_first_references(train[1]))
    val = held if split=="val" else collect("val",False)
    output, details = {}, []
    for h, rows in held.items():
        alpha = _direct(train[h],val[h],rows)
        calibration = _calibrate_common(train[h],train[h] if split=="val" else val[h],leave_group_out=split=="val")
        strata = defaultdict(list)
        for r in rows:
            strata[r["schedule"], r["durations"], r["backgrounds"], r["context"], r["panel"].tobytes()].append(r)
        if h>1:
            for group in strata.values():
                for j,r in enumerate(group):
                    donor = next((o for o in group[j+1:]+group[:j] if o["start_id"]!=r["start_id"]),None)
                    if donor is None:
                        continue
                    pred = swap_prediction(r,donor)
                    r["swap"] = _rmse(pred,r["truth"],r["panel"])
                    r["swap_matched_open"] = r["open"]
                    if donor["group"] != r["group"]:
                        r["independent_swap"] = r["swap"]
                    else:
                        independent = next((o for o in group if o["group"] != r["group"]
                                            and o["start_id"] != r["start_id"]), None)
                        if independent is not None:
                            r["independent_swap"] = _rmse(swap_prediction(r, independent), r["truth"], r["panel"])
        full_panel_controls = {} if h > 1 else None
        branches = _branch_scores(rows,train[h],swap_prediction,calibration["coefficient"],full_panel_controls=full_panel_controls)
        branches["common_shrinkage"] = calibration
        output[str(h)] = dict(scores=_scores_by_horizon(rows), direct_alpha=alpha, branches=branches)
        dynamics = {}
        for span in ("interval","from_origin"):
            measurements = [dict(group=r["group"], start_id=r["start_id"], **r["observed_dynamics"][span]) for r in rows]
            dynamics[span] = {k:_metric_summary(measurements,k,"group_macro") for k in _DYNAMICS_METRICS}
        output[str(h)]["observed_dynamics"] = dynamics
        if h>1:
            output[str(h)]["measured_restart_control"] = _measured_restart_control(rows, replay_measured, full_panel_controls)
            output[str(h)]["within_population_increment_rotation"] = _increment_rotation_scores(rows)
        for r in rows:
            details.append({k:r[k] for k in ("group","trajectory","horizon","open","direct","restart","persistence","swap",
                                              "skip_first_specific","first_reference_groups","observed_dynamics") if k in r})
    return dict(split=split, units="population mean, training-standardized RNA", horizons=output, rows=details,
                first_leg_change=first_leg_change_scores(train[1], held[1]),
                aggregation="RMSE on shared measured genes, equal trajectories within each group and equal groups",
                observed_dynamics="For each recorded interval and each prefix from origin, compare successive decoded "
                                  "open-loop population means with all valid cells of the matching measured endpoints "
                                  "on their shared genes. The prediction uses the capped origin. Start and endpoint RMSE "
                                  "are absolute. Displacement RMSE, direction cosine and predicted/observed amplitude "
                                  "ratio concern finite changes. Zero measured amplitude excludes ratios and cosines; "
                                  "zero predicted amplitude excludes cosines. Each metric counts eligible paths, "
                                  "distinct original trajectory starts and independent groups.",
                swap="exchange only prior population-mean latent displacement, holding own start and within-population deviations",
                skip_first_specific="Replace the first update of each origin cell with the mean predicted training-group "
                                    "displacement at the same first event, action, hours, panel and background. Carry "
                                    "the advanced clock and roll out the remaining actions without measured intermediates.",
                shrunk_common="Scale equal-group training branch differences by a multiplier in {0,.1,...,1}, selected "
                              "per horizon by group-macro branch RMSE. Full-panel and supported-gene scores are separate.",
                measured_restart_control="For horizons >1, exchange an observed prestep population between independent "
                                         "held-out groups with matched previous actions, known intervals, backgrounds, "
                                         "measurement panels, clocks and prestep geometry. Apply the recipient action "
                                         "with the same fitted readout. A final-action contrast requires one shared "
                                         "recorded prestep in both arms and uses the same alternate measurement for both. "
                                         "Score each distinct donor observation once within donor group, then weight donor "
                                         "groups equally. Own and swapped errors cover exactly the same recipient set. "
                                         "all_methods_matched compares six methods on the intersection of complete "
                                         "recipient endpoints or action contrasts, using their full shared RNA panel. "
                                         "Predicted and measured swaps use their respective eligible independent donors.",
                direct="train-only whole-sequence ridge per horizon, held-out validation selects alpha",
                branch_residual="Subtract the equal-group training mean A-minus-B contrast at the same background, "
                                "origin clock, durations and action schedules. Rows list arms in subtraction order. "
                                "Compare methods on identical supported pairs and genes, averaging pairs within group_id. "
                                "The swap uses both predicted prior displacements of another matching origin and averages "
                                "over eligible other groups. Measured restart uses the observed prestep RNA. "
                                "A shared recorded prestep ID identifies the same declared population observation. "
                                "The geometric median uses complete training contrasts on the held pair's panel, "
                                "with equal total weight per independent group.")


def _condition(row):
    return (row["backgrounds"], row["context"], row["durations"], row["schedule"])


def _change(row, endpoint):
    return np.asarray(row[endpoint], dtype=float) - row["start_rna"]


def _masked_mean(vectors):
    good = np.isfinite(vectors)
    count = good.sum(axis=0)
    return np.divide(np.where(good, vectors, 0.).sum(axis=0), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def _training_means(train):
    # An origin with several target replicates and a group with many origins
    # each get one vote at their corresponding level, separately per gene.
    changes = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in train:
        if row["durations"][0] is not None:
            changes[_condition(row)][row["group"]][row["start_id"]].append(
                np.where(row["panel"], _change(row, "truth"), np.nan))
    references = {}
    for key, groups in changes.items():
        means = [_masked_mean([_masked_mean(replicates) for replicates in origins.values()])
                 for origins in groups.values()]
        references[key] = _masked_mean(means), np.isfinite(means).sum(axis=0)
    return references


def _summary(rows, metrics):
    summary = dict(rows=len(rows), groups=len({r["group"] for r in rows}),
                   origins=len({(r["group"], r["origin"]) for r in rows}))
    for name in metrics:
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r[name] is not None:
                groups[r["group"]][r["origin"]].append(r[name])
        means = [np.mean([np.mean(values) for values in origins.values()]) for origins in groups.values()]
        summary[name] = float(np.mean(means)) if means else None
    return summary


def _first_leg_rmse(diff):
    return float(np.sqrt(np.mean(diff**2)))


def _within_plate(held):
    """Subtract held stratum means for scoring only. Require distinct measured origins."""
    strata = defaultdict(list)
    for row in held:
        if row.get("plate") and row.get("evaluation_arm") != "" and row["durations"][0] is not None:
            key = row["plate"], row.get("evaluation_arm"), _condition(row), row["panel"].tobytes()
            strata[key].append(row)
    scores = []
    eligible = 0
    for rows in strata.values():
        origins = defaultdict(list)
        for r in rows:
            origins[r["group"], r["start_id"]].append(r)
        if len({r["start_id"] for r in rows}) < 2:
            continue
        panel = rows[0]["panel"]
        if not panel.any():
            continue
        true = np.stack([np.mean([_change(r, "truth")[panel] for r in rs], axis=0) for rs in origins.values()])
        pred = np.stack([np.mean([_change(r, "prediction")[panel] for r in rs], axis=0) for rs in origins.values()])
        # Each distinct origin votes once per stratum. Metrics below then
        # weight independent groups equally, as in the rest of this report.
        # Subtract a common origin before centering so identical non-integer
        # measurements retain exactly zero variance after summation.
        true -= true[0].copy()
        pred -= pred[0].copy()
        true -= true.mean(axis=0)
        pred -= pred.mean(axis=0)
        for (group, origin), y, p in zip(origins, true, pred):
            scores.append(dict(group=group, origin=origin, squared_error=float(np.mean((p-y)**2)),
                               squared_observed=float(np.mean(y**2))))
        eligible += 1
    s = _summary(scores, ("squared_error", "squared_observed"))
    s["r2"] = 1 - s["squared_error"]/s["squared_observed"] if s["squared_observed"] else None
    s["strata"] = eligible
    return s


def first_leg_change_scores(train, held):
    """Score actual and forecast changes from the model-visible observed origin.

    Rows are the deduplicated first prefixes of evaluate_rollout. Training rows
    need no prediction. Partial panels may contribute to the measured reference
    per gene. Peer comparisons use the entire supported recipient panel.
    """
    reference = _training_means(train)
    held_by_condition = defaultdict(list)
    for r in held:
        held_by_condition[_condition(r)].append(r)
    scored, matched = [], []
    for r in held:
        key = _condition(r)
        if key not in reference:
            continue
        common, count = reference[key]
        use = r["panel"] & (count > 0)
        if not use.any():
            continue
        y = _change(r, "truth")[use] - common[use]
        p = _change(r, "prediction")[use] - common[use]
        norms = np.linalg.norm(y), np.linalg.norm(p)
        row = dict(group=r["group"], origin=r["start_id"], target=r["target_id"],
                   genes=int(use.sum()), training_groups_min=int(count[use].min()),
                   common_rmse=_first_leg_rmse(y), own_rmse=_first_leg_rmse(p-y),
                   excess_cosine=float(p @ y / (norms[0]*norms[1])) if all(norms) else None,
                   excess_norm_ratio=float(norms[1]/norms[0]) if norms[0] else None)
        scored.append(row)
        donors = []
        for d in held_by_condition[key]:
            if d["group"] == r["group"] or d["start_id"] == r["start_id"] or not d["panel"][use].all():
                continue
            wrong = d["prediction"][use] - d["start_rna"][use]
            donors.append(dict(group=d["group"], origin=d["start_id"], rmse=_first_leg_rmse(wrong-common[use]-y)))
        if donors:
            score = _summary(donors, ("rmse",))
            row.update(swap_rmse=score["rmse"], swap_groups=score["groups"])
            matched.append(row)
    return dict(candidate_rows=len(held), reference_matched=_summary(scored, ("common_rmse", "own_rmse",
                                                                              "excess_cosine", "excess_norm_ratio")),
                swap_matched=_summary(matched, ("common_rmse", "own_rmse", "swap_rmse")),
                within_plate=_within_plate(held), rows=scored,
                reference="Training measured first-step changes, equal origins within each group and equal groups; "
                          "same first action, context, background and known duration. Changes use the measured origin RNA.",
                swap="Apply another held group's predicted change to the recipient origin; compare on the same genes.",
                centering="Observed and predicted changes centered separately within explicit plate, optional arm, "
                          "protocol and measured panel. Held means are used only for this post-hoc score.")
