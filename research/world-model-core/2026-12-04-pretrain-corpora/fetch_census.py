"""Fetch one immutable Census H5AD on the dataset disk. Verified blocks can resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import fcntl
import uuid
import h5py


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def observation_rows(file):
    obs = file["obs"]
    index = obs[obs.attrs["_index"]]
    if isinstance(index, h5py.Group) and index.attrs.get("encoding-type") == "categorical":
        index = index["codes"]
    if not isinstance(index, h5py.Dataset) or index.ndim != 1:
        raise ValueError("Unsupported observation index encoding")
    return len(index)


def fetch(uid, dest, workers, expected):
    url = ("https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/"
           f"cell-census/2025-11-08/h5ads/{uid}.h5ad")
    final = dest / (uid + ".h5ad")
    part = dest / (uid + ".part")
    bitmap = dest / (uid + ".blocks")
    receipt = dest / (uid + ".json")
    with urlopen(Request(url, method="HEAD"), timeout=30) as response:
        size = int(response.headers["Content-Length"])
        etag = response.headers["ETag"]
    if size != expected:
        raise ValueError(f"source size changed: {size} != {expected}")
    if final.exists():
        old = json.loads(receipt.read_text())
        if final.stat().st_size == size and old["etag"] == etag and old["size"] == size:
            print("Previously completed", uid, flush=True)
            return
        raise ValueError("Existing file and receipt disagree")
    block_size = 8 * 1024 * 1024
    ident = [url, size, etag, block_size]
    if bitmap.exists() != part.exists():
        raise ValueError("Incomplete resume metadata; inspect manually")
    done = {}
    if bitmap.exists():
        with bitmap.open() as stream:
            if json.loads(stream.readline()) != ident:
                raise ValueError("Different source or chunk size")
            for line in stream:
                i, digest = json.loads(line)
                done[i] = digest
    else:
        part.touch(exist_ok=False)
        bitmap.write_text(json.dumps(ident) + "\n")
    count = (size + block_size - 1) // block_size
    with part.open("r+b", buffering=0) as fp, bitmap.open("a", buffering=1) as log:
        def get(i):
            begin = i * block_size
            end = min(begin + block_size, size) - 1
            wait = 1
            for attempt in range(6):
                try:
                    req = Request(url, headers={"Range": f"bytes={begin}-{end}", "If-Match": etag})
                    with urlopen(req, timeout=70) as response:
                        if (response.status != 206 or response.headers["ETag"] != etag or
                                response.headers["Content-Range"] != f"bytes {begin}-{end}/{size}"):
                            raise ValueError("Source range or ETag mismatch")
                        data = response.read(end - begin + 2)
                    if len(data) != end - begin + 1:
                        raise IOError("Short response")
                    if os.pwrite(fp.fileno(), data, begin) != len(data):
                        raise IOError("Short local write")
                    return hashlib.sha256(data).hexdigest()
                except (OSError, HTTPError) as exc:
                    if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                        raise
                    if attempt == 5:
                        raise
                    delay = exc.headers.get("Retry-After", "") if isinstance(exc, HTTPError) else ""
                    time.sleep(max(wait, int(delay) if delay.isdigit() else 0))
                    wait *= 2
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(get, i): i for i in range(count) if i not in done}
            for task in as_completed(tasks):
                i = tasks[task]
                done[i] = task.result()
                log.write(json.dumps([i, done[i]]) + "\n")
                if len(done) % 128 == 0:
                    print(f"{uid} {len(done)}/{count}", flush=True)
        os.fsync(fp.fileno())
    full = hashlib.sha256()
    with part.open("rb") as stream:
        for i in range(count):
            data = stream.read(block_size)
            if hashlib.sha256(data).hexdigest() != done[i]:
                raise IOError(f"Block {i} failed disk readback")
            full.update(data)
    if part.stat().st_size != size:
        raise IOError("Final file length mismatch")
    with h5py.File(part, "r") as h:
        cells = observation_rows(h)
        if "X" not in h or "var" not in h or cells == 0:
            raise ValueError("Invalid AnnData")
    write_json(receipt, dict(dataset_id=uid, url=url, release="2025-11-08", etag=etag,
                             size=size, sha256=full.hexdigest(), cell_rows=cells))
    part.rename(final)
    print("Completed", uid, size, cells, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("directory", type=Path)
    arg.add_argument("id", type=uuid.UUID)
    arg.add_argument("bytes", type=int)
    arg.add_argument("--workers", type=int, default=12)
    args = arg.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / (str(args.id) + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fetch(str(args.id), args.directory, args.workers, args.bytes)
