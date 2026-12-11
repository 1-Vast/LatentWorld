"""Fetch official GSE245582 files and pool measured human tissue counts by mouse."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd


MANIFEST = Path(__file__).with_name("source_manifest.json")
READ = 256 * 1024
RANGE = 8 * 1024**2


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(READ), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def assets(manifest):
    for row in manifest["sections"]:
        for kind, ext in manifest["extensions"].items():
            url = manifest["url_template"].format(gsm=row["gsm"], stem=row["stem"], extension=ext)
            yield url, row["bytes"][kind]


def download(asset, directory):
    url, total = asset
    dest = directory / url.rsplit("/", 1)[1]
    part = dest.with_suffix(dest.suffix + ".part")
    marker = part.with_suffix(".identity.json")
    receipt = dest.with_suffix(dest.suffix + ".receipt.json")
    if dest.exists() and receipt.exists():
        recorded = json.loads(receipt.read_text())
        if (recorded["url"] != url or dest.stat().st_size != total
                or sha256(dest) != recorded["sha256"]):
            raise ValueError(f"Existing input differs from its receipt: {dest}")
        return recorded

    for attempt in range(6):
        try:
            while not dest.exists() and (not part.exists() or part.stat().st_size < total):
                start = part.stat().st_size if part.exists() else 0
                end = min(start + RANGE, total) - 1
                headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=55) as r:
                    modified = r.headers.get("Last-Modified")
                    identity = {"url": url, "bytes": total, "last_modified": modified}
                    if start and (not modified or not marker.exists() or json.loads(marker.read_text()) != identity):
                        raise ValueError(f"Partial source identity changed: {part}")
                    if not start:
                        save_json(marker, identity)
                    if r.status == 206:
                        if r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                            raise ValueError(f"Unexpected range for {dest.name}")
                    elif r.status == 200 and start == 0 and r.headers.get("Content-Length") == str(total):
                        end = total - 1
                    else:
                        raise ValueError(f"Server did not serve the requested offset for {dest.name}")
                    remaining = end - start + 1
                    with part.open("ab") as f:
                        while remaining:
                            block = r.read(min(READ, remaining))
                            if not block:
                                raise OSError(f"Interrupted range in {dest.name}")
                            f.write(block)
                            remaining -= len(block)
                    if r.read(1):
                        raise ValueError(f"Oversize response for {dest.name}")
            break
        except (OSError, IncompleteRead) as error:
            if attempt == 5:
                raise
            delay = min(2**attempt, 30)
            response_headers = getattr(error, "headers", None)
            if response_headers is not None:
                retry_after = response_headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
            time.sleep(delay)

    source = dest if dest.exists() else part
    if source.stat().st_size != total:
        raise ValueError(f"Wrong byte count: {source}")
    with gzip.open(source, "rb") as f:
        while f.read(READ):
            pass  # consume and verify the full gzip CRC before publishing
    record = {"url": url, "bytes": total, "sha256": sha256(source)}
    if source == part:
        part.replace(dest)
    save_json(receipt, record)
    marker.unlink(missing_ok=True)
    return record


def section_counts(paths):
    with gzip.open(paths["features"], "rt") as f:
        features = list(csv.reader(f, delimiter="\t"))
    keep = [i for i, (gene, seq, kind) in enumerate(features)
            if gene.startswith("ENSG") and kind == "Gene Expression"]
    ids = [features[i][0] for i in keep]
    names = [features[i][1] for i in keep]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid human Ensembl axis")
    with gzip.open(paths["barcodes"], "rt") as f:
        barcodes = [line.strip() for line in f]
    with gzip.open(paths["positions"], "rt") as f:
        positions = [(row[0], int(row[1])) for row in csv.reader(f)]
    flag = dict(positions)
    if (len(flag) != len(positions) or len(set(barcodes)) != len(barcodes)
            or set(barcodes) != set(flag) or not set(flag.values()) <= {0, 1} or 1 not in flag.values()):
        raise ValueError("Spot identifiers or tissue flags disagree")
    tissue = np.array([flag[b] for b in barcodes], dtype=bool)
    totals = np.zeros(len(features), dtype=np.int64)
    seen = 0
    with gzip.open(paths["matrix"], "rt") as f:
        if f.readline().strip().lower() != "%%matrixmarket matrix coordinate integer general":
            raise ValueError("Unexpected count matrix encoding")
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        rows, cols, nnz = map(int, line.split())
        if (rows, cols) != (len(features), len(barcodes)):
            raise ValueError("Matrix dimensions and axis files disagree")
        for frame in pd.read_csv(f, sep=r"\s+", header=None, dtype=np.int64, chunksize=150000):
            genes, spots, counts = frame.to_numpy().T
            if (genes.min() < 1 or genes.max() > rows or spots.min() < 1
                    or spots.max() > cols or counts.min() < 0):
                raise ValueError("Count matrix contains an invalid coordinate or count")
            use = tissue[spots - 1]
            np.add.at(totals, genes[use] - 1, counts[use])
            seen += len(frame)
    human = totals[keep]
    if seen != nnz or human.sum() == 0:
        raise ValueError("Truncated or empty human count matrix")
    audit = {"spots": cols, "in_tissue": int(tissue.sum()), "entries": nnz,
             "all_tissue_umi": int(totals.sum()), "human_tissue_umi": int(human.sum())}
    return ids, names, human, audit


def aggregate(manifest, raw_dir, output):
    sections, meta, mice = [], [], defaultdict(list)
    axis = None
    for s in manifest["sections"]:
        paths = {k: raw_dir / (s["stem"] + "_" + ext) for k, ext in manifest["extensions"].items()}
        ids, names, counts, audit = section_counts(paths)
        if axis is None:
            axis = ids, names
        if (ids, names) != axis:
            raise ValueError("Slides disagree on the human input gene axis")
        mice[s["model"], s["mouse"], s["stage"], s["day"]].append(len(sections))
        sections.append(counts)
        meta.append({"gsm": s["gsm"], "model": s["model"], "mouse": s["mouse"],
                     "stage": s["stage"], "day": s["day"], **audit})
        print(f"Aggregated {s['gsm']}", flush=True)
    if (len(mice) != manifest["n_mice"] or any(len(ix) != 2 for ix in mice.values())
            or len({(model, mouse) for model, mouse, stage, day in mice}) != len(mice)):
        raise ValueError("Sections disagree with the 12 independent, destructive harvests")
    by_section = np.stack(sections)
    mouse_order = sorted(mice)
    by_mouse = np.stack([by_section[mice[unit]].sum(0) for unit in mouse_order])
    dest = output / "mouse_counts.npz"
    tmp = output / "mouse_counts.tmp.npz"
    np.savez_compressed(tmp, counts=by_mouse, gene_ids=np.asarray(axis[0]), gene_symbols=np.asarray(axis[1]),
                        model=np.array([x[0] for x in mouse_order]), mouse=np.array([x[1] for x in mouse_order]),
                        stage=np.array([x[2] for x in mouse_order]), day=np.array([x[3] for x in mouse_order]),
                        section_counts=by_section, section_gsm=np.array([m["gsm"] for m in meta]))
    tmp.replace(dest)
    save_json(output / "prepared_receipt.json",
              {"accession": manifest["accession"], "genes": len(axis[0]), "sections": meta,
               "mice": len(mouse_order), "counts_sha256": sha256(dest)})


if __name__ == "__main__":
    import fcntl  # acquisition runs in the authorized Linux work area

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    raw = args.work / "files"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with (args.work / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            receipts = list(pool.map(lambda asset: download(asset, raw), assets(manifest)))
        if len(receipts) != 96 or sum(r["bytes"] for r in receipts) != manifest["bytes"]:
            raise ValueError("Official count-file scope changed")
        save_json(args.work / "raw_receipt.json", {"manifest_sha256": sha256(MANIFEST), "files": receipts})
        if not args.fetch_only:
            aggregate(manifest, raw, args.work)
