"""Compare MR-PAMG against abundance-matched real pathways on the same patients."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from program import table


OUT = Path("program-validation")
SYSTEM = Path("../../operators/hallmark.gmt")
DEV = next(Path("..").glob("pdac.*/sc-frozen-dev/development.npz"))
OLD = json.loads(Path("program-locked.json").read_text())


def mr():
    s = (OUT / "authors.R").read_text()
    genes = re.findall(r'"([^"]+)"', re.search(r'Regulon\s*=\s*c\(([^)]*)\)', s)[1])
    weights = np.fromstring(re.search(r'Observed\.Score\s*=\s*c\(([^)]*)\)', s)[1], sep=",")
    assert len(genes) == len(weights) == 25
    return genes, weights


def features():
    genes, weight = mr()
    sets = {line.split("\t")[0]: set(line.split("\t")[2:]) for line in SYSTEM.read_text().splitlines()}
    wanted = set(genes).union(*sets.values())
    expr = {}
    with open("SC_metadata_matrix.txt") as f:
        md = {r["X"]: r for r in csv.DictReader(f, delimiter="\t")}
    with open("SC_raw_counts_matrix.txt", "rb") as f:
        barcodes = f.readline().decode().rstrip().split("\t")[1:]
        meta = [md[b] for b in barcodes]
        keep = np.array([r["qc_filtering"] == "Pass" for r in meta])
        patients = np.array([r["sample"] for r in meta])[keep]
        norm = 1e4 / np.array([float(r["nCount_RNA"]) for r in meta])[keep]
        for line in f:
            name, data = line.split(b"\t", 1)
            g = name.decode()
            if g in wanted:
                assert g not in expr
                expr[g] = np.log1p(np.fromstring(data, sep="\t", dtype=np.int32)[keep] * norm).astype("f4")
    assert set(genes) <= set(expr)
    tr = np.isin(patients, OLD["development"])
    names = sorted(expr)
    traits = np.array([(np.mean(expr[g][tr]), np.mean(expr[g][tr] > 0)) for g in names])
    traits /= np.maximum(traits.std(axis=0), 1e-8)
    t = [names.index(g) for g in genes]
    scores = {"mr": weight @ np.stack([expr[g] for g in genes])}
    matched = {}
    for program, members in sorted(sets.items()):
        pool = [i for i,g in enumerate(names) if g in members and g not in genes]
        row, col = linear_sum_assignment(cdist(traits[t], traits[pool]))
        assert len(row) == len(genes)
        matched[program] = [names[pool[i]] for i in col]
        x = np.stack([expr[g] for g in matched[program]])
        scores["positive/" + program] = x.mean(axis=0)
        scores["signed/" + program] = weight @ x
    rng = np.random.default_rng(4538721)
    x = np.stack([expr[g] for g in genes])
    scores["mr-equal-positive"] = x.mean(axis=0)
    for i in range(128):
        scores[f"perm/{i:03d}"] = rng.permutation(weight) @ x
    groups = sorted(set(patients))
    summ = []
    for v in scores.values():
        feats = []
        for g in groups:
            q = np.quantile(v[patients == g], [.25, .5, .75])
            feats.append([q[1], q[2] - q[0]])
        summ.append(feats)
    data = np.array(summ)
    ref = table()
    official = np.array([ref[p][1:] for p in groups])
    raw = scores["mr"]
    recomputed = data[0].copy()
    recomputed[:,0] -= np.mean(raw)
    recomputed /= np.std(raw, ddof=1)
    delta = np.abs(official - recomputed)
    record = {"samples":len(groups), "pass_cells":len(patients), "genes":genes,
              "max_median_iqr_discrepancy":delta.max(axis=0).tolist(),
              "median_median_iqr_discrepancy":np.median(delta,axis=0).tolist(),
              "matched":matched}
    (OUT/"feature-provenance.json").write_text(json.dumps(record, indent=2))
    np.savez_compressed(OUT/"program-features.npz", patients=groups, methods=list(scores), features=data)
    print({k:v for k,v in record.items() if k not in ("genes","matched")}, flush=True)


def estimate(x, y, q, mode="linear", penalty=1):
    base = np.nanmean(y, axis=0)
    if mode == "common":
        return np.broadcast_to(base, (len(q), *base.shape))
    x0, sd = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    a, b = (x-x0)/sd, (q-x0)/sd
    if mode == "rbf":
        d = cdist(a,a,metric="sqeuclidean")
        width = np.median(d[np.triu_indices(len(a),1)])
        k, kq = (np.exp(-t/max(width, 1e-9)) for t in (d,cdist(b,a,metric="sqeuclidean")))
    else:
        k, kq = a@a.T, b@a.T
        if x.shape[1] > 10:
            k /= x.shape[1]
            kq /= x.shape[1]
    residual = np.nan_to_num(y-base).reshape(len(x), -1)
    coef = np.linalg.solve(k + penalty*len(x)*np.eye(len(x)), residual)
    return base + (kq@coef).reshape(len(q),*base.shape)


def errors(pred, y):
    # Patient, endpoint, candidate primer, follow-up drug. Average all tied decisions.
    valid = np.isfinite(y).all(axis=2)
    ties = pred >= np.max(pred,axis=2,keepdims=True)-1e-12
    chosen = np.where(ties,y,0).sum(axis=2) / ties.sum(axis=2)
    return np.where(valid, np.max(y,axis=2)-chosen, np.nan)


def strong(x,y,q):
    options = [("common",1)] + [(m,p) for m in ("linear","rbf") for p in (.03,.3,1,3)]
    losses = []
    for mode,p in options:
        pred = []
        for i in range(len(x)):
            train = np.arange(len(x)) != i
            pred.append(estimate(x[train],y[train],x[i:i+1],mode,p)[0])
        losses.append(float(np.nanmean(np.nanmean(errors(np.stack(pred),y),axis=2)[:,0])))
    mode,p=options[np.argmin(losses)]
    return estimate(x,y,q,mode,p), [mode,p,losses]


def lock():
    z = np.load(OUT/"program-features.npz")
    dev = np.load(DEV)
    train, test = OLD["development"], OLD["test"]
    idx = z["patients"].tolist()
    a, b = [[idx.index(p) for p in group] for group in (train,test)]
    y = dev["y"][:,[dev["pats"].tolist().index(p) for p in train]].transpose(1,0,2,3)
    preds = {}
    cfg = {}
    for m, feat in zip(z["methods"].tolist(), z["features"]):
        preds[m] = estimate(feat[a],y,feat[b])
    mr_x = z["features"][0]
    preds["mr-median"] = estimate(mr_x[a,:1],y,mr_x[b,:1])
    preds["common"] = estimate(mr_x[a],y,mr_x[b],"common")
    preds["mr-direct"], cfg["mr-direct"] = strong(mr_x[a],y,mr_x[b])
    zf = np.load("features.npz")
    names = zf["patients"].tolist()
    assert len(set(names)) == len(names)
    for tag,x in (("mean",zf["mean"]),("mean-spread",np.c_[zf["mean"],zf["dispersion"]])):
        i,j=[[names.index(p) for p in group] for group in (train,test)]
        preds["rna-direct-"+tag],cfg["rna-direct-"+tag]=strong(x[i],y,x[j])
    np.savez_compressed(OUT/"program-predictions.npz", **preds)
    cfg["sha256"] = hashlib.sha256((OUT/"program-predictions.npz").read_bytes()).hexdigest()
    cfg["input"] = hashlib.sha256((OUT/"program-features.npz").read_bytes()).hexdigest()
    cfg["implementation"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/"lock.json").write_text(json.dumps(cfg,indent=2))


def score():
    lock = json.loads((OUT/"lock.json").read_text())
    assert hashlib.sha256((OUT/"program-predictions.npz").read_bytes()).hexdigest() == lock["sha256"]
    p = np.load(OUT/"program-predictions.npz")
    gold = np.load(DEV.parent.parent / "data.npz")
    y = gold["y"][:,[gold["pats"].tolist().index(g) for g in OLD["test"]]].transpose(1,0,2,3)
    mse = {}
    means = {}
    curves = {}
    for m in p.files:
        e = np.nanmean(errors(p[m],y),axis=2)
        curves[m] = e.tolist()
        means[m] = np.nanmean(e,axis=0).tolist()
        valid = np.isfinite(y).all(axis=2,keepdims=True)
        actual = y - np.mean(y,axis=2,keepdims=True)
        pred = p[m] - np.mean(p[m],axis=2,keepdims=True)
        mse[m] = np.sqrt(np.nanmean(np.where(valid,(actual-pred)**2,np.nan),axis=(0,2,3))).tolist()
    match = {}
    for prefix in ("positive/","signed/","perm/"):
        a=np.array([v for k,v in means.items() if k.startswith(prefix)])
        match[prefix] = {"total":len(a), "as_good":(a <= np.array(means["mr"])+1e-12).sum(axis=0).tolist(),
                         "median":np.median(a,axis=0).tolist()}
    result = {"patients":OLD["test"],"endpoints":["SBliss","ECGain"], "mean_regret":means,
              "per_patient_regret":curves, "centered_rmse":mse, "comparison":match}
    (OUT/"controls.json").write_text(json.dumps(result,indent=2))
    print({m:means[m] for m in ["common","mr","mr-median","mr-direct","rna-direct-mean","rna-direct-mean-spread"]}, match)


if __name__ == "__main__":
    {"features":features, "lock":lock, "score":score}[sys.argv[1]]()
