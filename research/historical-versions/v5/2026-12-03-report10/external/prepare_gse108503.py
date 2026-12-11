"""Prepare the two predefined GSE108503 sample groups separately."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SAMPLES = {
    "start": (["Sample_R01", "Sample_R02"], ["GSM2902375", "GSM2902376"]),
    "end": (["Sample_R03", "Sample_R04"], ["GSM2902377", "GSM2902378"]),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("stage", choices=SAMPLES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    columns, ids = SAMPLES[args.stage]
    table = pd.read_csv(args.raw, sep=r"\s+", usecols=["Symbol", *columns], keep_default_na=False)
    valid = table.Symbol.str.fullmatch(r"[A-Za-z0-9_.-]+") & ~table.Symbol.isin(["NA","---","-"])
    # Source quantifies genes; sum disjoint rows annotated with one gene symbol.
    values = table[valid].groupby("Symbol")[columns].sum()
    assert (values.to_numpy() >= 0).all() and np.isfinite(values).all().all()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output, genes=values.index.to_numpy(dtype=str),
                        expression=values.to_numpy(dtype=np.float64).T, sample_ids=np.array(ids))
    print(json.dumps(dict(file=args.output.name, samples=ids, genes=len(values),
                          raw_sha256=hashlib.sha256(args.raw.read_bytes()).hexdigest())))
