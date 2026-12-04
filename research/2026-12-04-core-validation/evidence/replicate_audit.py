"""Measure the reproducible part of a branch interaction using separate functional reads."""
from itertools import combinations
from pathlib import Path
import hashlib
import json

import numpy as np


ARCHIVE = Path("/root/autodl-tmp/lcw_branch_native_functional_20261204a")


def starting_key(stage, expression):
    return (str(stage), hashlib.sha256(np.asarray(expression).tobytes()).hexdigest())


def best_distribution(utilities):
    ties = np.isclose(utilities, utilities.max(), rtol=0, atol=1e-12)
    return ties / ties.sum()


def decision_ceiling(raw, indexes):
    ids = raw["ids"][indexes]
    stages = raw["stage"][indexes]
    y = raw["rep"][indexes]
    w = np.array([1 / (len(np.unique(ids)) * np.sum(ids == i)) for i in ids])
    levels = {"shared_stage": list(stages),
              "visible_input": [starting_key(s, row) for s, row in zip(stages, raw["start"][indexes])],
              "group": list(range(len(indexes)))}
    result = {}
    for name, keys in levels.items():
        strata = {}
        for i,key in enumerate(keys):
            strata.setdefault(key, []).append(i)
        optimistic, repeated, stability = 0., [], []
        all_reads = y.mean(-1)
        for rows in strata.values():
            avg = np.average(all_reads[rows], axis=0, weights=w[rows])
            chosen = best_distribution(avg)
            optimistic += w[rows] @ (all_reads[rows].max(1) - all_reads[rows] @ chosen)
        for r in range(y.shape[-1]):
            fit = np.delete(y,r,axis=-1).mean(-1)
            held = y[...,r]
            cost, same = 0., 0.
            for rows in strata.values():
                choice = best_distribution(np.average(fit[rows], axis=0, weights=w[rows]))
                cost += w[rows] @ (held[rows].max(1) - held[rows] @ choice)
                same += w[rows] @ (np.isclose(held[rows],held[rows].max(1,keepdims=True),rtol=0,atol=1e-12) @ choice)
            repeated.append(cost)
            stability.append(same)
        result[name] = dict(classes=len(strata), exact_observed_menu_floor=float(optimistic),
                            technical_repeat_regret=float(np.mean(repeated)),technical_repeat_win=float(np.mean(stability)))
    return result


def summarize(pairs, values):
    bucket = {}
    for (left,right), v in zip(pairs,values):
        for origin in (left,right):
            bucket.setdefault(origin,[]).append(float(v))
    return float(np.mean([np.mean(a) for a in bucket.values()]))


def run(tag):
    raw = np.load(ARCHIVE / (tag+"-input.npz"))
    preds = np.load(ARCHIVE / "out" / (tag+".npz"))
    idx = preds["row"]
    np.testing.assert_array_equal(raw["rep"][idx],preds["rep"])
    np.testing.assert_array_equal(idx[1::2],preds["partner"][::2])
    np.testing.assert_array_equal(raw["stage"][idx[::2]],raw["stage"][idx[1::2]])
    assert np.all(raw["ids"][idx[::2]] != raw["ids"][idx[1::2]])
    pairs = list(zip(raw["ids"][idx[::2]],raw["ids"][idx[1::2]]))
    ar,br = np.triu_indices(len(preds["actions"]),1)
    def interactions(v):
        group_diff = np.asarray(v,dtype=float)[::2]-np.asarray(v,dtype=float)[1::2]
        return group_diff[:,ar]-group_diff[:,br]
    measured = interactions(preds["rep"])
    products = np.stack([measured[...,r]*measured[...,s] for r,s in combinations(range(3),2)])
    reliable = summarize(pairs, products.mean((0,2)))
    apparent = summarize(pairs, (measured.mean(-1)**2).mean(1))
    summaries = {}
    models = {"common":preds["common"],"direct_ridge":preds["ridge"]}
    for tag_model in ("branch_open","branch_skip","branch_swap","branch_restart","direct_open","endpoint_open"):
        models[tag_model]=np.mean([preds[f"{tag_model}_{s}"] for s in (341,342)],axis=0)
    for name,pred in models.items():
        p = interactions(pred)
        gain = (2*p*measured.mean(-1)-p*p).mean(1)
        # Independent form uses the same prediction and the two distinct reads.
        residual = np.stack([(measured[...,r]-p)*(measured[...,s]-p) for r,s in combinations(range(3),2)])
        verified = summarize(pairs,products.mean((0,2))-residual.mean((0,2)))
        value = summarize(pairs,gain)
        np.testing.assert_allclose(value,verified,rtol=1e-9,atol=1e-10)
        summaries[name]=dict(mse_gain=value, fraction_of_repeat_signal=value/reliable if reliable>0 else None)
    same = [starting_key(raw["stage"][a],raw["start"][a])==starting_key(raw["stage"][b],raw["start"][b]) for a,b in idx.reshape(-1,2)]
    return dict(study=tag, menus=len(np.unique(idx)), independent_lineages=len(np.unique(raw["ids"][idx])),
                lineage_stage_pairs=len(pairs),pairs_with_identical_visible_inputs=int(sum(same)),
                repeat_energy=reliable, apparent_energy=apparent, repeat_fraction=reliable/apparent,
                candidate=summaries, hindsight_bounds=decision_ceiling(raw,np.unique(idx)),
                inputs_sha256=hashlib.sha256((ARCHIVE/(tag+"-input.npz")).read_bytes()).hexdigest())


if __name__=="__main__":
    results={tag:run(tag) for tag in ("CHLA9","A673")}
    Path("replicate_audit.json").write_text(json.dumps(results,indent=2))
    for tag, row in results.items():
        print(tag, row["repeat_fraction"], row["candidate"]["branch_open"],row["hindsight_bounds"])
