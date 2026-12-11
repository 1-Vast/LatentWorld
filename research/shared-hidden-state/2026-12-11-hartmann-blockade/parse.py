"""Reconcile public per-library raw counts across author contrast tables."""

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import tarfile

import numpy as np


SHA256 = {
    "early_on": "081a40b9d97e2d3a40baae8f18b87e52dda911f1ce0c16a43dcaec2b3382e703",
    "early_block": "4c5263c700a0b1fd3e86c4d2c7647ba27edd86835a481fa9ccef24a0d4e23e72",
    "early_only": "1a148a876ba239d4d39407e7f325441badf6f2e4734711bbda1ab348cf09528d",
    "late": "5a5c23335611edc32910e878801c2003338a2386ec2fa4d6ae30c1330774f12d",
}


def group(name):
    if name.startswith("ctrl"):
        return ("baseline", 5. if "_5h_" in name else 1.5, 0)
    if name.startswith("TGF_") and not name.startswith("TGF_I_"):
        return ("continue", 0., int(re.search(r"(\d+)h", name)[1]))
    cut = 5. if "_5h_" in name else 1.5
    kind = "inhibitor" if name.startswith("Inh_") else "block"
    return (kind, cut, int(re.search(r"(\d+)h", name)[1]))


def build(source):
    sources = {}
    appearances = Counter()
    for name, digest in SHA256.items():
        path = source/f"{name}.tar.xz"
        assert sha256(path.read_bytes()).hexdigest() == digest
        with tarfile.open(path) as archive:
            for entry in archive:
                if not entry.name.endswith(".csv"):
                    continue
                file = archive.extractfile(entry)
                reader = csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig"))
                columns = [key for key in reader.fieldnames if key.endswith("_count")]
                counts = {col: {} for col in columns}
                for r in reader:
                    gene = r["gene_id"].strip()
                    if not gene or not all(r[c] not in ("", "NA", None) for c in columns):
                        continue
                    for col in columns:
                        raw = float(r[col])
                        assert raw.is_integer() and raw >= 0., (col, gene, raw)
                        if gene in counts[col]:
                            assert counts[col][gene] == raw, (col, gene)
                        counts[col][gene] = int(raw)
                for col, vec in counts.items():
                    appearances[col] += 1
                    if col in sources:
                        common = vec.keys() & sources[col].keys()
                        assert len(common) > 19000 and all(vec[g] == sources[col][g] for g in common), col
                        sources[col] = {**sources[col], **vec}
                    else:
                        sources[col] = vec
    genes = sorted(set.intersection(*(set(s) for s in sources.values())))
    names = sorted(sources)
    values = np.asarray([[sources[n][g] for g in genes] for n in names], dtype=np.int64)
    assert len({sha256(r.tobytes()).hexdigest() for r in values}) == len(values) == 46, values.shape
    assert sum(appearances.values()) == 95 and len(genes) > 19000
    return genes, names, values, appearances


def main(source, out):
    genes, names, values, appearances = build(source)
    out.mkdir(parents=True, exist_ok=True)
    groups = [group(name) for name in names]
    np.savez_compressed(out/"counts.npz", genes=genes, names=names, counts=values)
    report = dict(genes=len(genes), unique_libraries=len(names), appearances=sum(appearances.values()),
                  groups={str(key): groups.count(key) for key in sorted(set(groups))},
                  duplicate_headers={k: v for k,v in sorted(appearances.items()) if v > 1})
    (out/"provenance.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
