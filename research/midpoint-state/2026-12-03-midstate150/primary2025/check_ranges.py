"""Compare retained bytes from each fresh shard with its pinned official source."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time

import requests

from fetch import BASE, REV


def verify_shard(shard):
    receipts = sorted(Path("rescore/ranges").glob(f"{shard}-*"))
    entry = receipts[len(receipts) // 2]
    _, _, start, limit = map(int, entry.name.split("-"))
    stop = min(start + 255, limit)
    with Path(f"layout/{shard}.pq").open("rb") as source:
        source.seek(start)
        cached = source.read(stop - start + 1)
    for attempt in range(4):
        try:
            q = f"{start}-{stop}"
            url = f"{BASE}/data/train-{shard:05d}-of-03388.parquet?verify={q}a{attempt}"
            response = requests.get(url, headers={"Range": "bytes=" + q}, timeout=30)
            response.raise_for_status()
            assert response.status_code == 206 and cached == response.content
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3)
    return dict(
        shard=shard,
        first_byte=start,
        bytes=len(cached),
        sha256=hashlib.sha256(cached).hexdigest(),
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as workers:
        rows = list(workers.map(verify_shard, range(5, 11)))
    Path("transfer-checks.json").write_text(
        json.dumps(dict(revision=REV, official_comparisons=rows), indent=2)
    )
