"""Transfer the published PDAC program to the independent bulk passage RNA panel."""
from pathlib import Path
import csv
import gzip
import json
import re
import numpy as np
from program_controls import estimate, mr, OUT


BASE = Path("/root/autodl-tmp/lcw_chla_readout100_20261204")
PAT = ["HO44","HO107","HO163","HO219","HO228"]
MED = ["PaTOM","WNT"]


def main():
    mrgenes, weights = mr()
    with open(OUT/"hgnc.tsv",newline="") as f:
        ref = {r["symbol"]:r["ensembl_gene_id"] for r in csv.DictReader(f,delimiter="\t") if r["status"]=="Approved"}
    ensg = [ref[g] for g in mrgenes]
    axis = np.load("/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz")["genes"].tolist()
    wanted = set(ensg+axis)
    selected = {}
    with gzip.open(BASE/"raw/pdo_counts.gz","rt") as f:
        samples = f.readline().strip().split("\t")[1:]
        total = np.zeros(len(samples))
        for line in f:
            g,r = line.rstrip().split("\t",1)
            arr = np.fromstring(r,sep="\t")
            assert arr.shape==total.shape
            total += arr
            if g in wanted:
                assert g not in selected
                selected[g] = arr
    assert set(ensg)<=set(selected)
    raw = np.stack([np.log1p(1e4*selected[g]/total) for g in ensg])
    ax = [g for g in axis if g in selected]
    full = np.stack([np.log1p(1e4*selected[g]/total) for g in ax])
    meta = gzip.open(BASE/"raw/GSE212014.soft.gz","rt").read()
    keys = {}
    for block in meta.split("^SAMPLE = ")[1:]:
        title = re.search(r"!Sample_title = (.*)",block)[1].strip()
        sample = re.search(r"!Sample_description = (.*)",block)[1].strip()
        pid, med, passage, rep = re.search(r"^(HO\d+)_(PATOM|WNT).*?_(?:P)?(\d+) \(biol rep (\d+)\)",title,re.I).groups()
        keys[sample] = (pid, "WNT" if med.upper()=="WNT" else "PaTOM", int(passage))
    assert set(samples) == set(keys)
    groups = [(p,m) for p in PAT for m in MED]
    rna, median_spread, n, fullgene = [], [], [], []
    score = weights @ raw
    for p,m in groups:
        ids = [i for i,s in enumerate(samples) if keys[s][:2] == (p,m)]
        n.append(len(ids))
        q1,med,q3 = np.percentile(score[ids],[25,50,75])
        median_spread.append([med,q3-q1])
        first = min(ids,key=lambda i:keys[samples[i]][2])
        rna.append([score[first]])
        fullgene.append(np.median(full[:,ids],axis=1))
    cells = np.array(median_spread)
    old = np.load(BASE/"out/PDO.npz")
    y = []
    for i in range(len(groups)):
        obs = old["y"][old["i"]==i]
        assert len(obs)>0 and np.allclose(obs,obs[0])
        y.append(obs[0])
    y=np.stack(y)
    labels=np.array([p for p,m in groups])
    media=np.array([m for p,m in groups])
    all_preds={}
    methods={"mr-earliest":np.array(rna), "mr-median":cells[:,:1],
             "mr-median-passage-iqr":cells, "direct-axis":np.array(fullgene)}
    for patient in PAT:
        tr,te=labels!=patient,labels==patient
        base = np.stack([np.mean(y[tr & (media==med)],axis=0) for med in media])
        all_preds.setdefault("common",[]).extend(base[te])
        for method,v in methods.items():
            vmean = np.stack([np.mean(v[tr & (media==med)],axis=0) for med in media])
            x = v-vmean
            p = estimate(x[tr],y[tr]-base[tr],x[te])+base[te]
            all_preds.setdefault(method,[]).extend(p)
            if method=="mr-median-passage-iqr":
                # Replace the patient's passages by each other patient's passages in the same medium.
                for donor in np.flatnonzero(np.array(PAT)!=patient):
                    donor_id=PAT[donor]
                    q=x[labels==donor_id]
                    arr=estimate(x[tr],y[tr]-base[tr],q)+base[te]
                    all_preds.setdefault(f"swap/{list(np.array(PAT)[np.array(PAT)!=patient]).index(donor_id)}",[]).extend(arr)
    result = {}
    for m,p in all_preds.items():
        pred=np.stack(p)
        tied=pred>=pred.max(axis=1,keepdims=True)-1e-12
        regret=y.max(axis=1)-(y*tied).sum(axis=1)/tied.sum(axis=1)
        contrast = (pred-pred.mean(axis=1,keepdims=True))-(y-y.mean(axis=1,keepdims=True))
        result[m]={"regret":float(regret.mean()),"per_patient_regret":regret.reshape(5,2).mean(axis=1).tolist(),
                   "selections":pred.argmax(axis=1).tolist(),"centered_RMSE":float(np.sqrt(np.mean(contrast**2)))}
    output={"patients":PAT, "media":MED,"functional_source":"PDO.npz; mean of figure 3B biological replicate points",
            "menu":["5-FU","Gemcitabine","SN-38","Docetaxel","Oxaliplatin"],
            "passages_per_group":n,"total_passages":len(samples),"matched_mr":len(ensg),"matched_axis":len(ax),
            "outcomes":result,"swapped_mean_regret":float(np.mean([v["regret"] for k,v in result.items() if k.startswith("swap/")]))}
    (OUT/"pdo.json").write_text(json.dumps(output,indent=2))
    print({k:round(v["regret"],5) for k,v in result.items()}, "swap",output["swapped_mean_regret"])


if __name__=="__main__":
    main()
