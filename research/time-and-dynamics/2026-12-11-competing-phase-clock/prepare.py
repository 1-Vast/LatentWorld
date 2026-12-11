"""Keep measured daughter phase ages, competing exits, and administrative censoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from openpyxl import load_workbook

CONDITIONS = {
    "A5": "lap-control", "B6": "lap-25", "C5": "lap-50", "D5": "lap-250",
    "A3": "gem-control", "C3": "gem-5", "C4": "gem-10", "D3": "gem-30",
}


def frames(value):
    result = round(value * 2)
    assert value * 2 == result and result >= 0
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = next((args.source / "thmm").glob("tHMM-*"))
    sys.path.insert(0, str(root.resolve()))
    from lineage.LineageInputOutput import import_exp_data

    tree = json.loads((args.source / "thmm-tree.json").read_text())
    files = {record["path"]: record["sha"] for record in tree["tree"] if "sha" in record}
    checks, rows = [], []
    counts = Counter()
    for file in sorted((root / "lineage/data/LineageData").glob("AU00*01_*.xlsx")):
        label = re.match(r"(AU00[678])01_([A-D][1-6])_", file.name)
        if label is None or label[2] not in CONDITIONS:
            continue
        blob = file.read_bytes()
        oid = hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
        assert oid == files[str(file.relative_to(root))]
        workbook = load_workbook(file, read_only=True, data_only=True)
        header, values = list(workbook.active.iter_rows(max_row=2, values_only=True))
        movie_end = int(values[header.index("exp_time")])
        workbook.close()
        lineages = import_exp_data(str(file))
        for lineage, cells in enumerate(lineages):
            ordered = sorted(cells, key=lambda cell: cell.gen)
            end = {}
            for cell in ordered:
                g1, g2 = cell.obs[2:4]
                start = 0 if cell.parent is None else end[cell.parent]
                length = frames(np.nansum([g1, g2]))
                end[cell] = start + length
                if cell.parent is None:
                    continue
                assert cell.obs[0] in (0, 1) or np.isnan(cell.obs[0])
                assert np.isfinite(g1)
                transition = frames(g1) if cell.obs[0] == 1 else -1
                death = cell.obs[0] == 0 or cell.obs[1] == 0
                division = cell.left is not None and cell.right is not None
                assert not (division and death)
                if transition >= 0:
                    assert np.isfinite(g2) and transition <= length
                outcome = 1 if division else 2 if death else 0
                assert end[cell] <= movie_end
                if outcome == 0:
                    assert end[cell] == movie_end
                if length <= 0:
                    counts[f"zero_length_{outcome}"] += 1
                    continue
                if transition == 0 or transition == length:
                    counts[f"transition_at_boundary_{outcome}"] += 1
                    continue
                rows.append((label[1], CONDITIONS[label[2]], file.stem, lineage, movie_end, start,
                             length, transition, outcome))
        checks.append([file.name, oid, len(lineages), movie_end])
    assert len(checks) == 75
    dtypes = (("batch", "U6"), ("action", "U12"), ("workbook", "U24"), ("family", "i4"),
              ("movie_end", "i4"), ("birth", "i4"), ("duration", "i4"), ("transition", "i4"), ("event", "i4"))
    data = np.array(rows, dtype=list(dtypes))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "daughters.npz"
    np.savez_compressed(path, cells=data)
    summary = {"repository": tree["sha"], "files": checks, "excluded": dict(counts),
               "daughters": len(data), "phase_transitions": int((data["transition"] >= 0).sum()),
               "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "by_batch": {b: {str(k): int(((data["batch"] == b) & (data["event"] == k)).sum())
                                 for k in range(3)} for b in sorted(set(data["batch"]))}}
    (args.output / "source.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
