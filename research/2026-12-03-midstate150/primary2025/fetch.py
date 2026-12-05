"""Range-download original public Tahoe bytes, with per-part range validation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import requests


REV = "349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"
BASE = f"https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/{REV}"


def fetch(path, destination, size):
    destination = Path(destination)
    if destination.exists() and destination.stat().st_size == size:
        return
    partdir = Path("ranges") / destination.name
    partdir.mkdir(parents=True, exist_ok=True)
    spans = [(a, min(a + 2**20, size) - 1) for a in range(0, size, 2**20)]

    def chunk(pair):
        a, b = pair
        cached = partdir / str(a)
        if cached.exists() and cached.stat().st_size == b - a + 1:
            return
        for attempt in range(4):
            try:
                result = requests.get(
                    f"{BASE}/{path}?chunk={a}-{b}",
                    headers={"Range": f"bytes={a}-{b}"},
                    timeout=(15, 65),
                )
                result.raise_for_status()
                if (
                    result.status_code != 206
                    or len(result.content) != b - a + 1
                    or result.headers.get("Content-Range", "").split("/")[0]
                    != f"bytes {a}-{b}"
                ):
                    raise ValueError(
                        f"invalid range {a} {result.status_code} {len(result.content)}"
                    )
                cached.write_bytes(result.content)
                return
            except (ValueError, requests.RequestException) as error:
                if attempt == 3:
                    raise
                time.sleep(2 + attempt)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(chunk, spans))
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as fh:
        for a, _ in spans:
            fh.write((partdir / str(a)).read_bytes())
    temp.replace(destination)


if __name__ == "__main__":
    fetch(sys.argv[1], sys.argv[2], int(sys.argv[3]))
