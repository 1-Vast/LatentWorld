"""Post-hoc worst-suffix stress test on saved SUM-seq history partitions."""

import argparse
import json
from pathlib import Path

import numpy as np


SCALES = (0.05, 0.10, 0.15)


def pair_result(mask, held, scale):
    gaps = held[mask] - scale
    return dict(within=int(np.sum(gaps <= 0)), total=int(len(gaps)),
                above=int(np.sum(gaps > 0)),
                mean_positive_part=float(np.maximum(gaps, 0).mean()) if len(gaps) else None,
                max_positive_part=float(max(gaps.max(), 0)) if len(gaps) else None)


def evaluate(run, out):
    out.mkdir(parents=True, exist_ok=True)
    folds = {}
    squared = {}
    tested = {}
    for d in range(3):
        with np.load(run/f"fold_{d}.npz", allow_pickle=False) as f:
            held = str(f["donors"][d])
            if int(f["held_donor"]) != d or d in f["train_donor"]:
                raise ValueError(f"Inconsistent held donor for fold {d}")
            histories = f["histories"]
            i,j = f["pairs"].T
            states, k = f["partitions"], f["size"]
            if list(map(tuple,states)) != sorted(map(tuple,states)):
                raise ValueError("Expected lexicographic partition enumeration")
            baseline = f["methods"].tolist().index("cross_both")
            frozen = int(f["selected"][baseline,2])
            average_obj = f["objective"][baseline]
            train = f["train_cdf"]
            diff = train[:,i] - train[:,j]
            cross = (diff[0] * diff[1]).mean(axis=-1)
            np.testing.assert_allclose(cross.mean(1), f["distance"][baseline,i,j], atol=1e-15)
            train_pair = np.max(np.maximum(cross,0), axis=1)
            merged = states[:,i] == states[:,j]
            train_cost = np.where(merged,train_pair[None,:],0).max(1)
            choices = []
            for n in range(1,7):
                candidates = np.flatnonzero(k == n)
                order = np.lexsort((candidates, average_obj[candidates], train_cost[candidates]))
                choices.append(int(candidates[order[0]]))
            minimax = choices[2]
            tol_choices = {}
            for scale in SCALES:
                min_k = int(k[train_cost <= scale**2].min())
                tol_choices[scale] = choices[min_k-1]

            # Every selection above uses the two training donors only.
            truth = f["truth"]
            held_sq_by_action = np.square(truth[i]-truth[j]).mean(-1)
            held_pair = np.sqrt(held_sq_by_action.max(1))
            held_worst_sq = np.where(merged, held_sq_by_action.max(1)[None,:], 0).max(1)
            pred = f["pred"]
            error = (pred[:,:,1]-pred[:,:,0]) - (truth[:,1]-truth[:,0])
            dd_mse = np.square(error[:,i]-error[:,j]).mean(axis=(1,2))
            np.testing.assert_allclose(dd_mse,f["mse"][:,f["metrics"].tolist().index("double")],atol=1e-15)

        def labels(p):
            return [histories[states[p]==c].tolist() for c in range(k[p])]

        arm = {}
        for method, subset in dict(frozen=[frozen], minimax=[minimax], random=np.flatnonzero(k==3)).items():
            mean_sq = [held_worst_sq[subset].mean(), dd_mse[subset].mean()]
            squared.setdefault(method,[]).append(mean_sq)
            arm[method] = dict(worst_within_rms=float(np.sqrt(mean_sq[0])),
                               double_rmse=float(np.sqrt(mean_sq[1])),
                               mean_worst_within_rms=float(np.sqrt(held_worst_sq[subset]).mean()))
        thresholds = {}
        for scale, p in tol_choices.items():
            eligible = train_pair <= scale**2
            if not np.all(eligible[merged[p]]):
                raise AssertionError("Selected partition contains a vetoed pair")
            summary = {}
            for scope, mask in (("all_train_eligible",eligible),("in_min_k_partition",merged[p])):
                summary[scope] = pair_result(mask,held_pair,scale)
                tested.setdefault((scale,scope),[]).append(held_pair[mask])
            thresholds[f"{scale:.2f}"] = dict(min_k=int(k[p]), classes=labels(p), **summary)
        folds[held] = dict(k3=arm, frozen_id=frozen, minimax_id=minimax, frozen_classes=labels(frozen),
                           minimax_classes=labels(minimax), eligible=thresholds)
        np.savez_compressed(out/f"fold_{d}.npz", donor=held, histories=histories, pairs=np.column_stack((i,j)),
                            signed_cross_by_action=cross, held_sq_by_action=held_sq_by_action,
                            train_worst_sq=train_cost, held_worst_sq=held_worst_sq, double_mse=dd_mse,
                            partitions=states, size=k, train_average_objective=average_obj,
                            minimax_ids=choices, frozen_id=frozen, scales=SCALES,
                            tolerance_ids=[tol_choices[s] for s in SCALES])
    overall = {}
    for method,v in squared.items():
        worst, double = np.sqrt(np.mean(v,axis=0))
        overall[method] = dict(worst_within_rms=float(worst), double_rmse=float(double),
                               mean_worst_within_rms=float(np.mean([f["k3"][method]["mean_worst_within_rms"]
                                                                    for f in folds.values()])))
    pooled = {}
    for (scale,scope), parts in tested.items():
        values = np.concatenate(parts)
        pooled.setdefault(f"{scale:.2f}",{})[scope] = pair_result(np.ones(len(values),dtype=bool),values,scale)
    summary = dict(status="post-hoc stress test; thresholds are descriptive CDF RMS units",primary_k=3,
                   aggregation="Worst RMS is sqrt(mean of each partition/donor's squared worst RMS). "
                               "Mean worst RMS also reported. Random averages all 90 three-class partitions. "
                               "Eligibility counts are donor-pair observations; positive_part includes zero for safe pairs.",
                   overall_k3=overall, pooled_pair_counts=pooled, donors=folds)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.run,args.out)
