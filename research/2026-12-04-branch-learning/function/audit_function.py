"""Independent, read-only audit of archived functional predictions. No training imports."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def unique_max(v):
    if not np.isfinite(v).all():
        return None
    ties = np.flatnonzero(np.abs(v - np.max(v)) <= 1e-10)
    return int(ties[0]) if len(ties) == 1 else None


def technical_winner(a):
    votes = [unique_max(x) for x in a.T]
    return votes[0] if votes[0] is not None and len(set(votes)) == 1 else None


def summarize(d, model):
    y = np.nanmean(d["rep"], axis=2)
    np.testing.assert_allclose(y, d["truth"], rtol=0, atol=1e-11)
    ids, stages, folds = d["ids"], d["stage"], d["fold"]
    seen_pairs = set()
    pairs, both = 0, 0
    per = defaultdict(lambda: defaultdict(list))
    triu = list(combinations(range(y.shape[1]), 2))
    aa, bb = np.array(triu).T
    pred = d[model]
    num_comparisons = 0
    for fold in np.unique(folds):
        for t in np.unique(stages[folds == fold]):
            rows = np.where((folds == fold) & (stages == t))[0]
            if len(rows) != 2:
                raise ValueError("Each comparison needs two distinct held lineages")
            left, right = rows
            key = tuple(sorted((ids[left], ids[right]))) + (t,)
            if key in seen_pairs or ids[left] == ids[right]:
                raise ValueError("Repeated lineage pair at the same phase")
            seen_pairs.add(key)
            if (d["row"][left] != d["partner"][right] or
                    d["partner"][left] != d["row"][right]):
                raise ValueError("Mismatched donor pairing")
            # Explicitly compute each of the actual drug-pair contrasts. No
            # variance shortcut or mean-centering against a learned reference.
            errors = []
            regrets = []
            winners = []
            for i in rows:
                measured = y[i, aa] - y[i, bb]
                predicted = pred[i, aa] - pred[i, bb]
                errors.append(predicted - measured)
                chosen = np.where(np.abs(pred[i] - pred[i].max()) <= 1e-10)[0]
                regrets.append(float(y[i].max() - y[i, chosen].mean()))
                winners.append(technical_winner(d["rep"][i]))
            num_comparisons += len(aa)
            did_sq = float(np.mean((errors[0] - errors[1]) ** 2))
            for j, i in enumerate(rows):
                per[str(ids[i])][str(t)].append((float(np.mean(errors[j]**2)), did_sq, regrets[j]))
            if all(w is not None for w in winners) and winners[0] != winners[1]:
                pairs += 1
                both += int(all(unique_max(pred[i]) == w for i, w in zip(rows, winners)))
    # Fold appearances for a menu, phases within a lineage, independent lineages.
    group_scores = [np.mean([np.mean(v, axis=0) for v in menus.values()], axis=0) for menus in per.values()]
    branch, interaction, regret = np.mean(group_scores, axis=0)
    return dict(contrast_rmse=float(np.sqrt(branch)), interaction_rmse=float(np.sqrt(interaction)),
                regret=float(regret), distinct_stable_pairs=pairs, both_hits=both,
                explicit_pair_scans=num_comparisons, lineages=len(per))


def effective_rank(x):
    return int(np.linalg.matrix_rank(x))


def check_subspaces(folder, label):
    details = []
    for f in sorted(folder.glob(f"{label}-weights-*.npz")):
        with np.load(f) as z:
            x, y = z["crossfit_shift"], z["crossfit_target"]
            a, b = z["basis_state"], z["basis_branch"]
            # Column rotations and changes of SVD sign leave the projector intact.
            distances = a @ a.T - b @ b.T
            details.append(dict(fold=f.stem, train_rows=len(z["train"]), train_shift_rank=effective_rank(z["train_displacements"]),
                                crossfit_shift_rank=effective_rank(x), crossfit_shift_max=float(np.max(abs(x))),
                                crossfit_target_rank=effective_rank(y), interaction_rank=effective_rank(y.T @ x),
                                projector_difference=float(np.linalg.norm(distances, ord=2))))
    if not details:
        raise ValueError("No fold weights available for independent rank verification")
    return details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    folder = args.folder
    reported = json.loads((folder/"scores.json").read_text())
    results = {}
    max_diff = 0.
    verified = 0
    for panel in ("CHLA9", "A673"):
        with np.load(folder/f"{panel}.npz", allow_pickle=False) as d:
            rows = {}
            for method in ("branch_open", "state_open", "common", "direct_full", "direct", "skip",
                           "branch_swap", "branch_restart", "branch_restart_swap", "state_restart"):
                scores = summarize(d, method)
                for key in ("contrast_rmse", "interaction_rmse", "regret", "distinct_stable_pairs", "both_hits"):
                    verified += 1
                    max_diff = max(max_diff, abs(scores[key]-reported[panel]["scores"][method][key]))
                rows[method] = scores
            results[panel] = dict(methods=rows, subspaces=check_subspaces(folder, panel),
                                  max_open_prediction_difference=float(np.max(abs(d["state_open"]-d["branch_open"]))),
                                  max_restart_prediction_difference=float(np.max(abs(d["state_restart"]-d["branch_restart"]))))
    if max_diff > 1.e-10:
        raise ValueError(f"Original scores diverged by {max_diff}")
    payload = dict(method="explicit unordered action-pair enumeration, balanced by menu and lineage",
                   verified_score_values=verified, max_difference=max_diff, panels=results)
    (folder/"independent-review.json").write_text(json.dumps(payload, indent=2)+"\n")
    print(json.dumps({k:dict(interaction=v["methods"]["branch_open"]["interaction_rmse"],
                             regret=v["methods"]["branch_open"]["regret"],
                             association_ranks=[f["interaction_rank"] for f in v["subspaces"]],
                             max_projection_change=max(f["projector_difference"] for f in v["subspaces"]))
                      for k,v in results.items()}))


if __name__ == "__main__":
    main()
