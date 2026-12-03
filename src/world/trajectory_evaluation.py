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
        r["direct_vector"] = p
        if np.isfinite(p[r["panel"]]).all():
            r["direct"] = _rmse(p,r["truth"],r["panel"])
            r["direct_matched_open"] = r["open"]
    return best[1]


def _scores_by_horizon(rows):
    metrics = ("open","restart","persistence","direct","direct_matched_open","swap","swap_matched_open",
               "skip_first_specific","skip_first_matched_open")
    return {k:{"group_macro_rmse":_macro(rows,k), "paths":sum(r.get(k) is not None for r in rows),
               "origins":len({r["start_id"] for r in rows if r.get(k) is not None}),
               "groups":len({r["group"] for r in rows if r.get(k) is not None})} for k in metrics}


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


def _branch_scores(rows, train, swap_prediction, coefficient=None):
    branches = list(_branch_pairs(rows))
    pairs,residual = _score_branch_pairs(branches,train,swap_prediction,coefficient)
    # A pair that differed earlier tests whole schedules. Only the matched
    # nonempty prefix isolates changing the final recorded action.
    selected = [i for i,(_,a,_,_) in enumerate(branches)
                if 1 < len(a["schedule"]) == residual["rows"][i]["first_differing_step"]]
    final_rows = [residual["rows"][i] for i in selected]
    final_action = _raw_branch_summary([pairs[i] for i in selected])
    final_action.update(shared_recorded_prestep_pairs=sum(r["shared_recorded_prestep_id"] is not None for r in final_rows),
                        comparisons=_branch_comparisons(final_rows,residual=True))
    return dict(**_raw_branch_summary(pairs), residual=residual, last_action_after_shared_prefix=final_action,
                candidate_paths=len(rows), candidate_groups=len({r["group"] for r in rows}))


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

    def swap_prediction(recipient, donor):
        before = recipient["before"]
        z = before["z"]+(donor["change"]-recipient["change"])[:,None]
        swapped = {**before,"z":z.masked_fill(~before["valid"][...,None],0)}
        return readout(world.step(swapped,*recipient["args"],**recipient["kwargs"]))

    def collect(role, forecast, first_references=None):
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
            skipped = None
            first_groups = 0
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
                         origin_clock=origin_clock,prestep_id=str(archive.sources[i]),
                         panel=panel0 & mask,features=np.concatenate(features).astype(float),truth=truth,start_rna=_numpy(x)[0])
                if forecast or (role=="train" and h==1):
                    a,ref = model.action(condition),model.reference(condition)
                    kw = dict(event=event,elapsed_hours=dt,source_kind=archive.source_kind if h==1 else "pretreatment")
                    if forecast:
                        r.update(before=current,change=world.state_mean(current)-z0,args=(a,ref),kwargs=kw)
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
                    restart = prediction if h==1 else readout(world.step(world.initial_state(obs),a,ref,**kw))
                    r.update(prediction=prediction,open=_rmse(prediction,truth,r["panel"]),
                             restart=_rmse(restart,truth,r["panel"]),
                             persistence=_rmse(r["start_rna"],truth,r["panel"]))
                    if h>1:
                        r["restart_vector"] = restart
                        r["first_reference_groups"] = first_groups
                        if r.get("skip_first_specific") is not None:
                            r["skip_first_matched_open"] = r["open"]
                # Alternative schedules often share an identical measured
                # prefix. Keep its training label and score only once.
                key = (r["start_id"],r["start_signature"],tuple(archive.target_ids[indices[:h]]),
                       r["durations"],r["schedule"],r["backgrounds"])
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
        branches = _branch_scores(rows,train[h],swap_prediction,calibration["coefficient"])
        branches["common_shrinkage"] = calibration
        output[str(h)] = dict(scores=_scores_by_horizon(rows), direct_alpha=alpha, branches=branches)
        for r in rows:
            details.append({k:r[k] for k in ("group","trajectory","horizon","open","direct","restart","persistence","swap",
                                              "skip_first_specific","first_reference_groups") if k in r})
    return dict(split=split, units="population mean, training-standardized RNA", horizons=output, rows=details,
                aggregation="RMSE on shared measured genes, equal trajectories within each group and equal groups",
                swap="exchange only prior population-mean latent displacement, holding own start and within-population deviations",
                skip_first_specific="Replace the first update of each origin cell with the mean predicted training-group "
                                    "displacement at the same first event, action, hours, panel and background. Carry "
                                    "the advanced clock and roll out the remaining actions without measured intermediates.",
                shrunk_common="Scale equal-group training branch differences by a multiplier in {0,.1,...,1}, selected "
                              "per horizon by group-macro branch RMSE. Full-panel and supported-gene scores are separate.",
                direct="train-only whole-sequence ridge per horizon, held-out validation selects alpha",
                branch_residual="Subtract the equal-group training mean A-minus-B contrast at the same background, "
                                "origin clock, durations and action schedules. Rows list arms in subtraction order. "
                                "Compare methods on identical supported pairs and genes, averaging pairs within group_id. "
                                "The swap uses both predicted prior displacements of another matching origin and averages "
                                "over eligible other groups. Measured restart uses the observed prestep RNA. "
                                "A shared recorded prestep ID identifies the same declared population observation. "
                                "The geometric median uses complete training contrasts on the held pair's panel, "
                                "with equal total weight per independent group.")
