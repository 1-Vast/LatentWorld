"""Finish only incomplete Cano range files using shorter checked requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import requests

from cano_remainder import BLOCK, MEMBER, run
from prepare_cano import ARCHIVE_BYTES, BASE, MEMBERS


def complete(staging, archive, offset, start, end):
    target = staging / f"{start:012d}.deflate"
    have = target.stat().st_size if target.exists() else 0
    if have > end - start:
        raise ValueError(f"Wrong retained range length for {target.name}")
    while start + have < end:
        a = offset + start + have
        b = min(a + (1 << 20), offset + end) - 1
        span = f"{a}-{b}"
        for attempt in range(5):
            try:
                headers = {"Range": "bytes=" + span, "Accept-Encoding": "identity"}
                with requests.get(BASE + archive, headers=headers, timeout=(30, 75)) as response:
                    response.raise_for_status()
                    expected = f"bytes {span}/{ARCHIVE_BYTES[archive]}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected Cano source range at {span}")
                    payload = response.content
                    if len(payload) != b - a + 1:
                        raise OSError(f"Short Cano range at {span}")
                break
            except (requests.exceptions.RequestException, OSError):
                if attempt == 4:
                    raise
                sleep(2 ** attempt)
        with target.open("ab") as output:
            output.write(payload)
        have += len(payload)


def main(source, staging, panel, prefix_bytes):
    if not (source / MEMBER).is_file():
        archive, offset, packed, _, _ = MEMBERS[MEMBER]
        intervals = [(start, min(start + BLOCK, packed)) for start in range(prefix_bytes, packed, BLOCK)]
        with ThreadPoolExecutor(max_workers=6) as workers:
            downloads = [workers.submit(complete, staging, archive, offset, start, end)
                         for start, end in intervals]
            for download in downloads:
                download.result()
    run(source, staging, panel, prefix_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("staging", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("prefix_bytes", type=int)
    args = parser.parse_args()
    main(args.source, args.staging, args.panel, args.prefix_bytes)
