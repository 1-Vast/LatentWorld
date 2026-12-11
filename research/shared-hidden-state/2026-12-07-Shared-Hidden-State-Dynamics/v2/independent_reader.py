"""Test independently fitted readouts of natural-trajectory midpoints."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def run(prior, state, out):
    sys.path.extend([str(prior/"code"), str(state/"code")])
    import probe
    from matched_rollout import strict_rows, row_groups, context, common_by_context

    evidence = prior/"evidence"
    frozen = json.loads((evidence/"frozen_config.json").read_text())
    manifest_path = evidence/"split_manifest.json"
    assert probe.digest(manifest_path) == frozen["split_sha256"]
    manifest, pop, _, clouds, masks = probe.load(manifest_path, True)
    by_edge = {r["edge_index"]: r for r in manifest["edges"]}
    previous = {(r["role"], r["trajectory_id"], r["target_id"]):r for r in manifest["edges"]}
    paths = [evidence/run/"predictions.npz" for run in ("development-final","historical-7")]
    for path in paths:
        assert probe.digest(path) == json.loads(path.with_name("verify.json").read_text())["npz_sha256"]
    with np.load(paths[0], allow_pickle=False) as dev, np.load(paths[1], allow_pickle=False) as hist:
        indices = strict_rows(dev, hist)
        receivers = [by_edge[int(hist["edge"][i])] for i in indices]
        first = [previous[(r["role"],r["trajectory_id"],r["source_id"])] for r in receivers]
        assert all(a["source_time_hours"]+a["elapsed_hours"]==b["source_time_hours"]
                   for a,b in zip(first,receivers))
        swap_rows = hist["current_swap"][:,indices]
        assert (swap_rows >= 0).all()
        swaps = [[by_edge[int(hist["edge"][i])] for i in draw] for draw in swap_rows]
        for draw in swaps:
            assert all(a["role"] == b["role"] and probe.time_key(a)==probe.time_key(b)
                       and a["group_id"] != b["group_id"] for a,b in zip(draw,receivers))
        pc = {str(pid): x[:pop[pid]["cells"]].mean(0, dtype=float)
              for pid,x in zip(hist["R1b_population_ids"],hist["R1b_embeddings"])}
        mask = np.stack([masks[a["source_id"]]&masks[b["source_id"]]&masks[b["target_id"]]
                         for a,b in zip(first,receivers)])
        np.testing.assert_array_equal(mask, hist["mask"][indices])
    role = np.array([r["role"] for r in receivers])
    fit = role == "fit"
    groups = row_groups(receivers)
    pairs = sorted({(probe.time_key(a), probe.time_key(b)) for a,b,k in zip(first,receivers,fit) if k})
    schedule = np.asarray([[pair==(probe.time_key(a),probe.time_key(b)) for pair in pairs]
                           for a,b in zip(first,receivers)],dtype=float)
    assert np.all(schedule.sum(1)==1)
    start = np.stack([pc[a["source_id"]] for a in first])
    mid = np.stack([pc[b["source_id"]] for b in receivers])
    end_state = np.stack([pc[b["target_id"]] for b in receivers])
    start_rna = np.stack([clouds[a["source_id"]].mean(0,dtype=float) for a in first])
    mid_rna = np.stack([clouds[b["source_id"]].mean(0,dtype=float) for b in receivers])
    end_rna = np.stack([clouds[b["target_id"]].mean(0,dtype=float) for b in receivers])
    first_delta, second_delta = mid_rna-start_rna, end_rna-mid_rna
    common = common_by_context(schedule,fit,second_delta,groups,probe.weights)
    alpha = 100

    # The downstream head is fitted to measured midpoint states alone.
    generator = probe.Ridge(np.c_[schedule[fit],start[fit]], mid[fit],groups[fit],alpha,len(pairs))
    reader = probe.Ridge(np.c_[schedule[fit],mid[fit]], second_delta[fit],groups[fit],alpha,len(pairs))
    predicted = generator(np.c_[schedule,start])
    predicted_mid_mse = np.mean((mid-predicted)**2,axis=1)
    phase_middle = common_by_context(schedule,fit,mid,groups,probe.weights)
    arms = {"common":common, "observed":reader(np.c_[schedule,mid]),
            "predicted":reader(np.c_[schedule,predicted]), "start":reader(np.c_[schedule,start]),
            "phase_mean_state":reader(np.c_[schedule,phase_middle]),
            "fixed_half_update":reader(np.c_[schedule,(predicted+mid)/2])}
    swap_losses = np.stack([probe.mean_losses(reader(np.c_[schedule,[pc[r["source_id"]] for r in draw]]),
                                             second_delta,mask) for draw in swaps])
    scores = {name:probe.mean_losses(value,second_delta,mask) for name,value in arms.items()}
    scores.update(swapped=swap_losses.mean(0), midpoint_pc_mse=predicted_mid_mse)
    for arm in ("observed","predicted"):
        correction = arms[arm]-arms["phase_mean_state"]
        energy = probe.mean_losses(correction, np.zeros_like(correction), mask)
        alignment = (scores["phase_mean_state"] + energy - scores[arm])/2
        scores[f"{arm}_state_energy"] = energy
        scores[f"{arm}_state_alignment"] = alignment

    # Both heads below receive exactly the same first- and second-leg labels.
    design1,design2 = np.c_[schedule,np.zeros(len(role))],np.c_[schedule,np.ones(len(role))]
    labels = np.r_[np.c_[mid[fit],first_delta[fit]],np.c_[end_state[fit],second_delta[fit]]]
    paired_groups = np.r_[groups[fit], groups[fit]]
    for label,stepwise in (("two_step_direct",False),("two_step_recursive",True)):
        matrix = np.r_[np.c_[design1[fit],start[fit]],np.c_[design2[fit],(mid if stepwise else start)[fit]]]
        mdl = probe.Ridge(matrix,labels,paired_groups,alpha,design1.shape[1])
        leg1 = mdl(np.c_[design1,start])
        leg2 = mdl(np.c_[design2,leg1[:,:mid.shape[1]] if stepwise else start])
        total = leg1[:,mid.shape[1]:] + leg2[:,mid.shape[1]:]
        scores[label] = probe.mean_losses(total,end_rna-start_rna,mask)

    studies = np.asarray([r["background_id"] for r in receivers])
    result = {}
    for cohort in ("development","historical_dev"):
        cohort_mask = role == cohort
        buckets = {"all":cohort_mask}
        buckets.update({str(s):cohort_mask & (studies==s) for s in np.unique(studies)})
        buckets.update({str(c):cohort_mask & (groups[:,0]==c) for c in np.unique(groups[cohort_mask,0])})
        result[cohort] = {}
        for key, keep in buckets.items():
            means = {name:probe.grouped(value[keep],groups[keep]) for name,value in scores.items()}
            fixed = min(means["start"],means["swapped"])
            benefit = fixed-means["observed"]
            retain = (fixed-means["predicted"])/benefit if benefit>0 else None
            result[cohort][key] = dict(edges=int(keep.sum()), mse=means, retention=retain)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"reader_edges.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,["edge","role","study","culture","trajectory","component",*scores])
        writer.writeheader()
        for i,r in enumerate(receivers):
            if not fit[i]:
                writer.writerow(dict(edge=r["edge_index"],role=r["role"],study=r["background_id"],
                                     culture=r["group_id"],trajectory=r["trajectory_id"],component=r["component"],
                                     **{key:value[i] for key,value in scores.items()}))
    receipt = dict(split_sha256=frozen["split_sha256"], fitting_edges=int(fit.sum()), ridge_alpha=alpha,
                   model_fits="Independently fitted objectives on the same frozen fit groups",
                   retention_reference="Lower of unchanged start-state and matched-swap MSE",
                   score=result)
    (out/"reader.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--state",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.prior,args.state,args.out)
