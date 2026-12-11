"""Recover the small missing condition workbooks from the pinned Howard archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from prepare import COMMIT, INTERVAL_SHEETS, PLATES


def run(source, overlay):
    tree = json.loads((source.parent / "howard-tree.json").read_text(encoding="utf-8"))
    assert tree["sha"] == COMMIT
    blobs = {row["path"]: row for row in tree["tree"] if row["type"] == "blob"}
    missing = []
    for plate, (line, _, _) in PLATES.items():
        names = ([f"{n}Int" for n in INTERVAL_SHEETS[plate]] if plate in INTERVAL_SHEETS
                 else [f"{n}treat" for n in range(1, 6)])
        for name in names:
            key = f"{line}-Conditions-Data/{plate}_{name}_conditions.xlsx"
            if not (source / key).is_file():
                assert key in blobs, key
                missing.append(key)

    def obtain(key):
        item = blobs[key]
        out = overlay / key
        url = "https://raw.githubusercontent.com/brocklab/Drug-Response-Dynamics-Model-Calibration/" + COMMIT + "/" + quote(key)
        size = item["size"]
        out.parent.mkdir(exist_ok=True, parents=True)
        existing = out.is_file()
        if existing:
            data = out.read_bytes()
        else:
            with urlopen(url, timeout=45) as response:
                if response.status != 200:
                    raise ValueError(f"Unexpected response {response.status} for {key}")
                data = response.read(size + 1)
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if len(data) != size or blob != item["sha"]:
            raise ValueError(f"Data integrity failure for {key}")
        if not existing:
            staging = out.with_suffix(".xlsx.part")
            staging.write_bytes(data)
            staging.replace(out)
        return dict(path=key, bytes=size, sha256=hashlib.sha256(data).hexdigest(), git_blob=blob, source=url)

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(obtain, missing))
    (overlay / "clock_sources.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"{len(records)} workbooks verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("overlay", type=Path)
    args = p.parse_args()
    run(args.source, args.overlay)
