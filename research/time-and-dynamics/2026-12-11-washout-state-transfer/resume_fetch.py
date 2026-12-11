"""Complete the public gzip from its verified first tranche and HTTP ranges."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
from pathlib import Path
import shutil
from urllib.request import Request, urlopen


NAME = "GSE342354_Processed_data.txt.gz"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE342nnn/GSE342354/suppl/" + NAME
LAST_MODIFIED = "Tue, 04 Aug 2026 22:14:38 GMT"
START = 8_000_000
SIZE = 14_586_789
BLOCK = 1_000_000


def fetch(start, stop):
    end = stop - 1
    req = Request(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=50) as reply:
        if (reply.status != 206 or reply.headers["Content-Range"] != f"bytes {start}-{end}/{SIZE}"
                or reply.headers["Last-Modified"] != LAST_MODIFIED):
            raise ValueError(f"Wrong remote entity at offset {start}")
        data = reply.read()
    if len(data) != end - start + 1:
        raise ValueError(f"Short response at offset {start}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish-tail", action="store_true")
    args = parser.parse_args()
    raw = Path("raw")
    source = raw / NAME
    if not source.is_file():
        source = raw / (NAME + ".part")
    start, block, suffix = START, BLOCK, ".assembled"
    if args.finish_tail:
        source = raw / (NAME + ".assembled.part")
        start, block, suffix = 14_000_000, 100_000, ".tail"
    with source.open("rb") as stream:
        prefix = stream.read(start)
    if len(prefix) != start or prefix[:2] != b"\x1f\x8b":
        raise ValueError("Source has no complete first tranche")
    partial = raw / (NAME + suffix + ".part")
    starts = range(start, SIZE, block)
    stops = (min(begin + block, SIZE) for begin in starts)
    with ThreadPoolExecutor(max_workers=6) as pool, partial.open("wb") as stream:
        stream.write(prefix)
        for data in pool.map(fetch, starts, stops):
            stream.write(data)
    if partial.stat().st_size != SIZE:
        raise ValueError("Reassembled compressed size differs from official length")
    with gzip.open(partial, "rb") as stream, open("/dev/null", "wb") as sink:
        shutil.copyfileobj(stream, sink)
    partial.replace(raw / (NAME + suffix))


if __name__ == "__main__":
    main()
