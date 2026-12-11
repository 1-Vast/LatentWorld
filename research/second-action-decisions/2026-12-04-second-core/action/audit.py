"""Recompute held-source contrasts from drug pairs and test the open-loop input boundary."""
from itertools import combinations
from pathlib import Path
import json
import os
import sys

import numpy as np
import study


def replicates(name):
    if name == "CHLA":
        base = Path("/root/autodl-tmp/lcw_different100_8mTduj")
        result = {}
        with np.load(base/"stages.npz") as z:
            for st, m in json.loads((base/"metadata.json").read_text()).items():
                if st.endswith("_low"):
                    for i, g in enumerate(m["ids"]):
                        result[st.split("_")[0], g] = z[st+"_assays"][i]
        return result
    base = Path("/root/autodl-tmp/lcw_stage2_amplitude50_20261204")
    sys.path.insert(0, str(base))
    import data
    wd = Path.cwd()
    os.chdir(base)
    try:
        panel, _ = data.ewing()
    finally:
        os.chdir(wd)
    return {(st,g): v[3] for st,g,v in zip(panel.context, panel.ids, panel.all_doses)}


def audit(name):
    scores = json.loads(Path(name+"-scores.json").read_text())
    summary = {}
    d = study.load(name)
    with np.load(name+"-pred.npz") as saved:
        p, y, groups, cases, keys = [saved[k] for k in ["pred","truth","groups","case_ids","keys"]]
        with np.load("replay/"+name+"-pred.npz") as repeated:
            assert set(saved.files) == set(repeated.files)
            assert all(np.array_equal(saved[k],repeated[k]) for k in saved.files)
            summary["exact_replay_arrays"] = len(saved.files)
    assert Path("replay", name+"-scores.json").read_bytes() == Path(name+"-scores.json").read_bytes()
    pairs = [u.split(":") for u in cases]
    k = y.shape[1]
    drug_i,drug_j = np.triu_indices(k,1)
    gpair = groups.reshape(-1,2)
    unique_groups = np.unique(groups)
    lookup = {(s,g):r for r,(s,g) in enumerate(zip(d["s"],d["g"]))}
    rows = [lookup[st,g] for held,st,g in pairs]
    assert np.array_equal(d["y"][rows],y)
    for i in range(0,len(cases),2):
        aa,st,g = pairs[i]
        bb,stage,other = pairs[i+1]
        assert aa == bb and st == stage and g != other and {g,other} == set(aa.split("-"))
    overall_max = 0.0
    for j,key in enumerate(keys):
        gap = p[:,j]-y
        loss = (gap[:,drug_i]-gap[:,drug_j])
        emse = np.square(loss[::2]-loss[1::2]).mean(1)*(k-1)/(2*k)
        mse = np.array([emse[(gpair == g).any(1)].mean() for g in unique_groups])
        selected = np.array([max(v)-v[np.argmax(e)] for v,e in zip(y,p[:,j])])
        regret = np.mean([selected[groups==g].mean() for g in unique_groups])
        diff = max(abs(float(mse.mean()**.5)-scores["scores"][key]["interaction_RMSE"]),
                   abs(float(regret)-scores["scores"][key]["regret"]))
        overall_max = max(overall_max, diff)
    summary["pairwise_direct_recomputation_max_error"] = overall_max
    assert overall_max < 1e-12
    summary["drug_pairs_per_matched_pair"] = len(drug_i)
    summary["matched_same_history_pairs"] = len(gpair)
    summary["ground_truth_winners"] = dict(zip(*[a.tolist() for a in np.unique(d["a"][d["y"].argmax(1)],return_counts=True)]))
    summary["scored_biological_sources"] = len(unique_groups)
    ids = {str(key):i for i,key in enumerate(keys)}
    anchored = p[:,ids["cache only"]]
    measured = p[:,ids["read measured"]]
    swap = np.arange(len(y))^1
    swapped_measured = anchored+(measured-anchored)[swap]
    for title,v in [("own_measured", measured),("swapped_measured_keep_own_start",swapped_measured)]:
        a = np.argmax(v,axis=1)
        regret = np.max(y,axis=1)-y[np.arange(len(y)),a]
        err = v-y
        herr = (err[:,drug_i]-err[:,drug_j])[::2]-(err[:,drug_i]-err[:,drug_j])[1::2]
        mses = np.mean(herr**2,axis=1)*(k-1)/(2*k)
        yy = np.argmax(y,axis=1)
        diff = yy[::2] != yy[1::2]
        summary[title] = {
            "interaction_RMSE":float(np.mean([mses[(gpair==g).any(axis=1)].mean() for g in unique_groups])**.5),
            "regret":float(np.mean([regret[groups==g].mean() for g in unique_groups])),
            "both_correct_among_different":int(np.sum(diff & (a[::2]==yy[::2]) & (a[1::2]==yy[1::2])))}
    rng = np.random.default_rng(43223)
    changes = []
    configurations = 0
    for a,b in combinations(unique_groups,2):
        hold = np.isin(d["g"],[a,b])
        tr,te = np.flatnonzero(~hold),np.flatnonzero(hold)
        if not list(study.matches(d,te)):
            continue
        poison = dict(d)
        for key in ["y","d"]:
            poison[key] = d[key].copy()
            poison[key][te] = rng.normal(size=poison[key][te].shape)*100
        orig = study.fit(d,tr,te)
        check = study.fit(poison,tr,te)
        for fam in ["common","direct","cache","update","ordinary two step"]:
            for code,z in orig[fam].items():
                changes.append(float(np.abs(z-check[fam][code]).max()))
                configurations += 1
        assert study.choose(d,tr) == study.choose(poison,tr)
    summary["held_labels_and_measured_displacements_poisoned"] = {"fold_configurations":configurations,
                                                                   "max_open_loop_change":max(changes)}
    assert max(changes) == 0
    if name != "PDTX":
        reps = replicates(name)
        obs = np.stack([reps[st,g] for held,st,g in pairs])
        assert np.allclose(np.nanmean(obs,axis=2),y)
        # Only complete technical measurements enter this diagnostic.
        interactions = obs[::2] - obs[1::2]
        valid = np.isfinite(interactions).all(axis=2)
        strength,contributions,apparent = [],[],[]
        idx = {str(key):i for i,key in enumerate(keys)}
        for row, ok in enumerate(valid):
            v = interactions[row,ok]
            v = v-v.mean(axis=0)
            strength.append(np.mean([np.mean(v[:,i]*v[:,j]) for i,j in combinations(range(v.shape[1]),2)]))
            apparent.append(float((v.mean(axis=1)**2).mean()))
            increment = {}
            for key in ("cache only","predict update","read measured","direct measured"):
                pp = p[2*row,idx[key],ok]-p[2*row+1,idx[key],ok]
                pp = pp-pp.mean()
                increment[key] = float((2*pp*v.mean(axis=1)-pp**2).mean())
            contributions.append(increment)
        def aggregate(values):
            return float(np.mean([np.asarray(values)[(gpair==u).any(axis=1)].mean() for u in unique_groups]))
        stable = aggregate(strength)
        summary["technical_repeat_variation"] = {
            "complete_action_fraction":float(valid.mean()),
            "repeated_energy":stable,"repeatable_over_apparent":stable/aggregate(apparent),
            "fraction_of_repeatable_variation_explained":{
                key:aggregate([t[key] for t in contributions])/stable for key in contributions[0]}}
    return summary


if __name__=="__main__":
    reports = {name:audit(name) for name in ("CHLA","A673","PDTX")}
    Path("audit.json").write_text(json.dumps(reports,indent=2))
