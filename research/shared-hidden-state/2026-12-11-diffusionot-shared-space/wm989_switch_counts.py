"""Read documented WM989 barcode libraries in memory and validate author bytes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import struct
import time
import zlib

import numpy as np
import pandas as pd
import requests


HERE = Path(__file__).resolve().parent
INDEX = HERE.parent.parent / "second-action-decisions/2026-12-04-second-core/decision-time/barcodes/source-index.json"
SIZE = 1706772751
REF_MD5 = "53baf971538746f6240dc906c750fff5"
ACTIONS = ("Cis", "CoCl2", "DabTram")
ROUTES = [(a, b) for a in ACTIONS for b in ACTIONS if (a, b) != ("DabTram", "DabTram")]
LABELS = ["FirstSample", *ACTIONS, *(f"{a}to{b}" for a, b in ROUTES)]
SPIKES = {"Lin413102", "Lin236236", "Lin196617", "Lin305777", "Lin312030", "Lin390707"}


def fetch(file_id, interval=None):
    url = f"https://ndownloader.figshare.com/files/{file_id}"
    headers = {"Range": f"bytes={interval[0]}-{interval[1]}", "Accept-Encoding": "identity"} if interval else {}
    for attempt in range(5):
        try:
            res = requests.get(url, params={"rnd": time.time_ns()}, headers=headers, timeout=(12, 70))
            res.raise_for_status()
            if interval:
                start, stop = interval
                expected = f"bytes {start}-{stop}/{SIZE}"
                if res.status_code != 206 or res.headers.get("Content-Range") != expected:
                    raise ValueError(f"Unexpected range response for {interval}")
                if len(res.content) != stop - start + 1:
                    raise ValueError(f"Truncated range {interval}")
            return res.content
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise


def read_counts():
    manifest = json.loads(INDEX.read_text(encoding="utf8"))
    reference = fetch(44157530)
    if hashlib.md5(reference).hexdigest() != REF_MD5:
        raise ValueError("Unexpected clone-feature reference version")
    ref = pd.read_csv(io.BytesIO(reference), usecols=["name", "sequence"])
    assert ref.name.is_unique and ref.sequence.is_unique
    included = ~ref.name.isin(SPIKES).to_numpy()
    loc = pd.Series(np.arange(len(ref)), index=ref.sequence)
    assert int((~included).sum()) == len(SPIKES)
    primary = [row for row in manifest["primary"] if row["group"] in LABELS]
    secondary = []
    for action in ACTIONS:
        first = next(row for row in primary if row["group"] == action)
        eligible = [row for row in manifest["entries"] if row["group"] == action and row != first]
        second = min(eligible, key=lambda row: ("run3" in row["name"], len(row["name"]), row["name"]))
        secondary.append({**second, "group": action + "_update"})
    entries = primary + secondary
    counts = {label: np.zeros(len(ref), dtype=np.int64) for label in LABELS}
    counts.update({label + "_update": np.zeros(len(ref), dtype=np.int64) for label in ACTIONS})

    def lane(row):
        start = row["offset"]
        data = fetch(manifest["zip"], (start, start + row["compressed"] + 640))
        assert data[:4] == b"PK\x03\x04" and struct.unpack_from("<H", data, 8)[0] == 8
        fn, extra = struct.unpack_from("<HH", data, 26)
        assert PurePosixPath(data[30:30 + fn].decode()).name == row["name"]
        start = 30 + fn + extra
        raw = zlib.decompress(data[start:start + row["compressed"]], -15)
        assert len(raw) == row["size"] and zlib.crc32(raw) == row["crc"]
        tab = pd.read_csv(io.BytesIO(raw), sep="\t", header=None, names=["barcode", "reads"])
        positive = tab[tab.reads > 0]
        dest = loc.reindex(positive.barcode.str[16:]).to_numpy()
        matched = np.isfinite(dest)
        totals = np.bincount(dest[matched].astype(int), weights=positive.reads.to_numpy()[matched],
                             minlength=len(loc)).astype(np.int64)
        return totals, {k: row[k] for k in ("name", "group", "crc", "compressed")}

    receipt = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for totals, meta in pool.map(lane, entries):
            counts[meta["group"]] += totals
            receipt[meta["name"]] = meta
            print("CRC verified", meta["name"], flush=True)
    row_names = LABELS + [label + "_update" for label in ACTIONS]
    mat = np.stack([counts[label][included] for label in row_names])
    assert np.all(mat.sum(1) > 0)
    return ref.name.to_numpy()[included], mat, {
        "figure_article": 25024466, "zip_file": manifest["zip"], "reference_md5": REF_MD5,
        "mode": "one documented technical library per group and separate measured-cut libraries",
        "matched_reads": dict(zip(row_names, mat.sum(1).tolist())), "members": receipt,
    }
