"""Audit a frozen PDAC extrapolation, its patient assignment, and the raw input join."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def raw_features(folder):
    with (folder / "SC_metadata_matrix.txt").open() as stream:
        records = {r["X"]: r for r in csv.DictReader(stream, delimiter="\t")}
    formal = np.load("/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz")
    features = np.load(folder / "features.npz")
    axes = dict(zip(formal["genes"].astype(str), formal["symbols"].astype(str)))
    lookup = {axes[g]: i for i,g in enumerate(features["genes"])}
    selected = {k:lookup[k] for k in sorted(lookup, key=lambda s:hashlib.sha256(s.encode()).digest())[:13]}
    group_ids = features["sample_ids"].tolist()
    expected = [[],[]]
    with (folder / "SC_raw_counts_matrix.txt").open("rb") as stream:
        header = stream.readline().decode().rstrip().split("\t")[1:]
        rec = [records[s] for s in header]
        totals = np.array([int(float(x["nCount_RNA"])) for x in rec])
        ids = np.array([x["sample"]+"/"+x["batch"] if x["qc_filtering"]=="Pass" else "excluded" for x in rec])
        for row in stream:
            gene, payload = row.split(b"\t",1)
            name = gene.decode()
            if name not in selected:
                continue
            col = selected[name]
            y = np.asarray(payload.split(), float)
            for j,sid in enumerate(group_ids):
                which = ids==sid
                vals = np.log1p((y[which]/totals[which])*1e4)
                assert which.sum()==features["n_cells"][j]
                expected[0].append(abs(vals.mean()-features["mean"][j,col]))
                expected[1].append(abs(vals.std()-features["dispersion"][j,col]))
    assert len(expected[0])==len(group_ids)*len(selected)
    assert max(max(expected[0]),max(expected[1])) < 1e-10
    return dict(recomputed_scalars=sum(map(len,expected)), genes=list(selected), max_mean=float(max(expected[0])),
                max_dispersion=float(max(expected[1])), patient_batches=dict(zip(features["patients"].tolist(),
                [s.split("/")[1] for s in group_ids])))


def regret(y,q):
    mask = np.isfinite(y).all(axis=1)
    chosen = np.isclose(q,q.max(axis=1,keepdims=True),rtol=0,atol=1e-12)
    v = np.where(mask,np.nanmax(y,axis=1)-np.nansum(y*chosen,axis=1)/chosen.sum(axis=1),np.nan)
    return np.nanmean(v,axis=1)


def review(q):
    src = q.data.resolve()
    sys.path.insert(0,str(src))
    import sc_validate as sv
    folder=q.matrix.resolve()
    hold=q.locked.resolve()
    result = raw_features(folder)
    r=json.loads((hold/"locked.json").read_text())
    features=folder/"features.npz"
    dev_path=src/"sc-frozen-dev"
    D = np.load(dev_path/"development.npz")
    people,mean,disper,_,_=sv.load_input(features,D["vocab"])
    tr,te=r["development"],r["new_test"]
    train=[people.index(p) for p in tr]
    test=[people.index(p) for p in te]
    fits = D["y"][:,[D["pats"].tolist().index(p) for p in tr]]
    gold = np.load(src/"data.npz")
    truth=gold["y"][0,[gold["pats"].tolist().index(p) for p in te]]
    p=np.load(hold/"locked.npz")
    result["all_full_menus"]=int(np.isfinite(truth).all(axis=1).sum())
    groups=[np.array([j for j,t in enumerate(te) if result["patient_batches"][t]==g]) for g in ["R1","R2"]]
    orders=[]
    for pair in itertools.product(*[list(itertools.permutations(ix)) for ix in groups]):
        ix=np.arange(len(te))
        for loc,assigned in zip(groups,pair):
            ix[loc]=assigned
        orders.append(ix)
    met={}
    for name in ["mean_direct","mean_rank1","mean_dispersion_direct","mean_dispersion_rank1"]:
        z=p[name][:,0]
        own=regret(truth,z)
        permutation=np.asarray([regret(truth,z[ix]).mean() for ix in orders])
        met[name]=dict(own=own.mean(),permutations=len(orders),mean_wrong_including_identity=permutation.mean(),
                       fraction_at_least_as_good=float(np.mean(permutation<=own.mean()+1e-12)),
                       per_patient=dict(zip(te,own.tolist())))
    # Permute just the test residual dispersion block, keeping test means and the trained
    # centering map fixed. Obtain all 7 x 7 cross-predictions once for each frozen head.
    a,b,_=sv.feature_blocks(mean[train],disper[train],mean[test],disper[test],"mean_dispersion")
    dimension=b.shape[1]//2
    queries=np.concatenate((np.repeat(b[:,:dimension],len(b),axis=0),np.tile(b[:,dimension:],(len(b),1))),axis=1)
    out=sv.profiles(fits,a,queries)
    for mode in ("rank1","direct"):
        j=r["hyperparameters"]["mean_dispersion"][mode]
        probs=out[mode][j].reshape(len(b),len(b),2,10,5)[:,:,0]
        own=regret(truth,probs[np.arange(len(b)),np.arange(len(b))])
        assert np.allclose(own,regret(truth,p["mean_dispersion_"+mode][:,0]))
        s=np.asarray([regret(truth,probs[np.arange(len(b)),ix]).mean() for ix in orders])
        met["dispersion_only_"+mode]=dict(own=own.mean(),permutations=len(orders),mean_wrong_including_identity=s.mean(),
            fraction_at_least_as_good=float(np.mean(s<=own.mean()+1e-12)))
    result["within_batch"]=met
    # Replace every held patient's full functional history, then rebuild the development
    # file. Relock in a fresh directory with the changed official file and fixed split.
    variation=hold/"modified-labels"
    variation.mkdir()
    data={k:gold[k].copy() for k in gold.files}
    jj=[data["pats"].tolist().index(p) for p in te]
    moved=np.isfinite(data["y"][:,jj]).sum()
    data["y"][:,jj]=np.arange(2*len(jj)*10*5).reshape(2,len(jj),10,5)+1000
    np.savez_compressed(variation/"data.npz",**data)
    for name in ["join.json","SC-PROTOCOL.md"]:
        shutil.copy2(src/name,variation/name)
    os.chdir(variation)
    sv.split(variation/"dev")
    sv.lock(features,variation/"dev",variation/"relocked")
    pp=np.load(variation/"relocked"/"locked.npz")
    changes=[np.max(abs(p[m]-pp[m])) for m in p.files if m!="patients"]
    assert max(changes)==0.
    result["changed_measured_function_readouts"]=int(moved)
    result["protected_prediction_scalars"]=sum(p[m].size for m in p.files if m!="patients")
    result["max_prediction_change"]=float(max(changes))
    (hold/"sc-confirm-audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print({k:v for k,v in result.items() if k not in ["patient_batches","within_batch","genes"]})


if __name__=="__main__":
    a=argparse.ArgumentParser()
    for v in ("matrix","data","locked"):
        a.add_argument("--"+v,type=Path,required=True)
    review(a.parse_args())
