"""Estimate cross-tissue donor directions from the training bags. All IO is server-side."""
from pathlib import Path
import json

import numpy as np
import pandas as pd


CORPUS = Path("/root/autodl-tmp/lcw_corpora_20261204")


def prepare():
    folder = CORPUS / "pilot/static"
    def read(key):
        return np.load(folder / (key + ".npy"), mmap_mode="r")
    valid, x = read("source_valid"), read("source_x")
    train = np.flatnonzero(read("split") == "train")
    assert read("source_observed")[train].all()
    donors, names = read("source_donor_id"), read("source_sample_id")
    bags = {}
    for i in train:
        organ = names[i].split("/")[-1].split("_")[1].lower().removesuffix("s")
        key = (str(donors[i]), organ)
        total, count = bags.get(key, (0, 0))
        bags[key] = (total + x[i, valid[i]].sum(0, dtype=float), count + valid[i].sum())
    data = {k: v / n for k, (v, n) in bags.items()}
    blocks = []
    ids = []
    organs = []
    for organ in sorted({o for d, o in data}):
        ds = sorted(d for d, o in data if o == organ)
        if len(ds) < 2:
            continue
        arr = np.stack([data[d, organ] for d in ds])
        blocks.append((arr - arr.mean(0)) * (len(ds) / (len(ds) - 1)))
        ids.extend(ds)
        organs.extend([organ] * len(ds))
    np.savez_compressed("donor-tissue.npz", x=np.concatenate(blocks), donor=ids, tissue=organs,
                        genes=read("feature_names"))
    meta = dict(cells=int(valid[train].sum()), bags=len(train), donors=len(set(donors[train])),
                tissue_pairs=len(ids), retained_tissues=len(set(organs)),
                eligible_donors=sum(ids.count(d)>1 for d in set(ids)))
    Path("donor-tissue.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


def basis(x, donor, tissue, kind):
    if kind == "permuted":
        rng = np.random.default_rng(215)
        donor = donor.copy()
        for organ in np.unique(tissue):
            ix = np.flatnonzero(tissue == organ)
            donor[ix] = rng.permutation(donor[ix])
    _, sigma, vt = np.linalg.svd(x, full_matrices=False)
    if kind == "pca":
        return vt[:8].T
    coords = x @ vt.T
    cross = np.zeros((len(sigma),len(sigma)))
    for d in np.unique(donor):
        r = coords[donor == d]
        if len(r)>1:
            v = r.sum(0)
            cross += (np.outer(v,v) - r.T @ r) / (len(r)*(len(r)-1))
    eig, vec = np.linalg.eigh(cross)
    return vt.T @ vec[:,eig>0][:,-8:][:,::-1]


def external(name):
    source = Path("/root/autodl-tmp/lcw_horizon10_20261203/source")
    z = np.load(source / (name + ".npz"))
    table = pd.read_csv(CORPUS / "catalog/genes.tsv", sep="\t")
    lookup = {str(g).split(".")[0]: j for j,g in enumerate(z["genes"])}
    rows = [(row.gene_id, lookup[key]) for row in table.itertuples()
            if (key := (row.gene_symbol if name=="sleep" else row.gene_id)) in lookup]
    genes, idx = zip(*rows)
    return z["x"][:,:3,list(idx)].astype(float), list(genes), z["groups"].astype(str), z["times"][:3], None


if __name__ == "__main__":
    prepare()
