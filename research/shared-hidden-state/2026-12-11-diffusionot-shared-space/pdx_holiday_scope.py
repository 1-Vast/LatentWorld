"""Audit public CNA clone support for independent patient-level drug-holiday tests."""
import gzip
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import requests


ROOT = "https://raw.githubusercontent.com/molonc/drug_resistant_material/main/materials/cell_clones/"
FILES = {
    "SA609": "b5b53b0306ad2328cba9d01fbfd2cc333f70709255791365ade561004baf43f2",
    "SA535": "a87ac7d39cb6746b2379ab23a2f9054a6c7b978bf6ae992948ecd1bbd5ab7faa",
    "SA1035": "f60ac694db89c2332767de35780dfdb36f8b93e9f29551e9df956bcdf4b96598",
}


def audit(name, checksum):
    url = ROOT + name + "_cell_clones_metadata.csv.gz"
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != checksum:
        raise ValueError(f"Unexpected metadata content for {name}")
    table = pd.read_csv(io.BytesIO(gzip.decompress(response.content)))
    if not table.cell_id.is_unique:
        raise ValueError(f"Non-unique cell entries for {name}")
    table["arm"] = table.treatment_desc.str.split().str[-1]
    table["passage"] = table.timepoint.str[1:].astype(int)
    bag = {}
    samples = {}
    for (point, arm), group in table.groupby(["passage", "arm"]):
        clones = group.clone_id.value_counts()
        bag[point, arm] = clones
        samples[f"X{point}/{arm}"] = {"ids": sorted(group.sample_id.unique().tolist()),
                                      "cells": len(group), "assigned_clone_cells": int(clones.sum()),
                                      "clones": len(clones)}
    anchors = {}
    for cut in sorted(table.passage.unique()):
        keys = [(cut - 1, "Rx"), (cut, "Rx"), (cut + 1, "Rx"), (cut + 1, "RxH")]
        if keys[0] not in bag:
            keys[0] = (cut - 1, "UnRx")
        if any(key not in bag for key in keys):
            continue
        # Pt5 X9 Rx and RxH were excluded by the paper's RNA QC. Keep them in the raw
        # ledger for DNA context and expose the exclusion explicitly for RNA follow-up.
        shared = {threshold: len(set.intersection(*(set(bag[key][bag[key] >= threshold].index)
                                                   for key in keys))) for threshold in (1, 5, 10)}
        anchors[f"X{cut}"] = {"readouts": [f"X{p}/{a}" for p, a in keys], "shared_clone_counts": shared,
                               "contains_rna_qc_exclusion": name == "SA535" and any(
                                   p == 9 and a in {"Rx", "RxH"} for p, a in keys)}
    return {"source": url, "sha256": checksum, "rows": len(table), "samples": samples,
            "candidate_four_bag_panels": anchors}


def main():
    info = {name: audit(name, checksum) for name, checksum in FILES.items()}
    path = Path(__file__).with_name("pdx_holiday_scope.json")
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    for name, record in info.items():
        print(name, record["rows"], record["candidate_four_bag_panels"])


if __name__ == "__main__":
    main()
