"""Recalculate one cell per batch and assay day from the complete original count row."""
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main(root, genes, out):
    group = defaultdict(list)
    with gzip.open(root / "GSE114412_Stage_5.all.cell_metadata.tsv.gz","rt") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            barcode = row["library.barcode"]
            m = re.match(r"^stg5diff(\d+)_S5d(\d+)_", barcode)
            assert m.groups() == (row["Differentiation"],row["CellWeek"])
            group[tuple(map(int,m.groups()))].append(barcode)
    rng = np.random.default_rng(20261210)
    check = {}
    for (batch, day), names in sorted(group.items()):
        chosen = rng.choice(sorted(names),64,replace=False)
        if int(day) < 4:
            check[chosen[0]] = (int(batch),int(day))
    archive = np.load(out / "hues8_edges.npz")
    with genes.open() as f:
        mapping_dict = {r["gene_id"]:r["gene_symbol"] for r in csv.DictReader(f,delimiter="\t")}
    mapping = np.array([mapping_dict[v] for v in archive["feature_names"]])
    errors, totals = [], []
    with gzip.open(root / "GSE114412_Stage_5.raw_indrops_counts.tsv.gz","rt") as f:
        symbols = np.array(next(f).rstrip().split("\t")[1:])
        panel_counts = Counter(mapping)
        mask = np.isin(mapping, symbols) & np.array([bool(g) and panel_counts[g]==1 for g in mapping])
        ambiguous, counts = np.unique(symbols,return_counts=True)
        mask &= ~np.isin(mapping,ambiguous[counts>1])
        assert np.array_equal(mask,archive["source_observed"][0])
        idx = {g:i for i,g in enumerate(symbols)}
        ix = [idx[g] for g in mapping[mask]]
        for line in f:
            barcode,text = line.split("\t",1)
            if barcode not in check:
                continue
            batch,day = check.pop(barcode)
            values = np.array(text.split(),dtype=np.int64)
            denom = sum(map(int,values))
            ref = np.log1p(1e4*values[ix]/denom)
            side = "target" if day==3 else "source"
            index = (batch-1)*3+min(day,2)
            actual = archive[side+"_x"][index,0,mask]
            totals.append((int(denom),int(values[ix].sum())))
            errors.append(float(np.max(np.abs(ref-actual))))
            if not check:
                break
    assert not check and len(errors)==8 and max(errors)<1e-5
    report = dict(verified_cells=len(errors),max_error=max(errors),all_vs_panel_counts=totals,
                  source_original_columns=len(symbols),metadata_batch_day_matches=sum(map(len,group.values())),
                  bag_sha256=hashlib.sha256((out / "hues8_edges.npz").read_bytes()).hexdigest())
    (out / "hues8_verify.json").write_text(json.dumps(report,indent=2))
    print(report)

if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
