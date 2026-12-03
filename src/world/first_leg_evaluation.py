"""Offline diagnostics of observed and forecast first-step population changes."""
from collections import defaultdict

import numpy as np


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


def _rmse(diff):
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
                   common_rmse=_rmse(y), own_rmse=_rmse(p-y),
                   excess_cosine=float(p @ y / (norms[0]*norms[1])) if all(norms) else None,
                   excess_norm_ratio=float(norms[1]/norms[0]) if norms[0] else None)
        scored.append(row)
        donors = []
        for d in held_by_condition[key]:
            if d["group"] == r["group"] or d["start_id"] == r["start_id"] or not d["panel"][use].all():
                continue
            wrong = d["prediction"][use] - d["start_rna"][use]
            donors.append(dict(group=d["group"], origin=d["start_id"], rmse=_rmse(wrong-common[use]-y)))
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
