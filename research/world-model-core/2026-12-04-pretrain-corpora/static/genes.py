"""Choose a shared RNA vocabulary from Tabula training donors and raw counts."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


FORMAL_HELD = {"TSP1": "val", "TSP10": "test"}
PILOT_HELD = {"TSP4": "val", "TSP5": "test"}


def strings(group, name):
    field = group[name]
    if isinstance(field, h5py.Group):
        categories = field["categories"].asstr()[:].astype(str)
        codes = field["codes"][:].astype("int64")
        return np.append(categories, "")[np.where(codes >= 0, codes, len(categories))]
    return field.asstr()[:].astype(str)


def tabula_eligible(obs):
    assay = obs["assay"]
    accepted = np.flatnonzero(np.char.startswith(assay["categories"].asstr()[:].astype(str), "10x"))
    return obs["is_primary_data"][:].astype(bool) & np.isin(assay["codes"][:], accepted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("h5ad", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with h5py.File(args.h5ad) as f:
        obs, var, matrix = f["obs"], f["raw/var"], f["raw/X"]
        genes, symbols = strings(var, "_index"), strings(var, "feature_name")
        donors = strings(obs, "donor_id")
        train = tabula_eligible(obs) & ~np.isin(donors, list(FORMAL_HELD) + list(PILOT_HELD))
        allowed = (strings(var, "feature_type") == "protein_coding") & np.char.startswith(genes, "ENSG")
        frequencies = collections.Counter(symbols)
        allowed &= np.array([s != "" and frequencies[s] == 1 for s in symbols])
        ptr = matrix["indptr"][:]
        rng = np.random.default_rng(20261204)
        n = 0
        donor_counts = collections.Counter()
        sums = np.zeros(len(genes), dtype="float64")
        squares = sums.copy()
        detection = np.zeros(len(genes), dtype="int64")
        rna = np.char.startswith(genes, "ENSG")
        for lo in rng.permutation(np.arange(0, len(train), 128)):
            hi = min(lo + 128, len(train))
            included = np.flatnonzero(train[lo:hi])
            if not len(included):
                continue
            begin, end = ptr[lo], ptr[hi]
            cols = matrix["indices"][begin:end]
            vals = matrix["data"][begin:end].astype("float64")
            for j in included:
                start, stop = ptr[lo+j]-begin, ptr[lo+j+1]-begin
                col, value = cols[start:stop], vals[start:stop]
                keep = rna[col] & (value > 0)
                col, value = col[keep], value[keep]
                if not len(value):
                    continue
                if not np.isfinite(value).all() or np.any(value != np.rint(value)) or len(np.unique(col)) != len(col):
                    raise ValueError("invalid count row in feature selection")
                y = np.log1p(value * 10000 / value.sum())
                sums[col] += y
                squares[col] += y*y
                detection[col] += 1
                donor_counts[str(donors[lo+j])] += 1
                n += 1
            if n >= 16384:
                break
        candidate = np.flatnonzero(allowed & (detection >= 0.02*n))
        if len(candidate) < 2048:
            raise ValueError("insufficient observed coding genes")
        variance = squares/n - (sums/n)**2
        chosen = candidate[np.lexsort((genes[candidate], -variance[candidate]))[:2048]]
        chosen = chosen[np.argsort(genes[chosen])]
    content = "gene_id\tgene_symbol\n" + "".join(f"{genes[i]}\t{symbols[i]}\n" for i in chosen)
    args.output.write_bytes(content.encode("utf-8"))
    receipt = dict(cells=n, donor_cells=donor_counts, candidates=len(candidate), genes=len(chosen),
                   held_formal=FORMAL_HELD, held_pilot=PILOT_HELD, seed=20261204,
                   source=str(args.h5ad), sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                   method="select by train-only log1p(CP10k) variance, at least 2% detected, Ensembl coding genes with unique symbols")
    args.output.with_suffix(".audit.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
