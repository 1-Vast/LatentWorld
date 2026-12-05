"""Inspect the source layout using only Parquet file footers and small labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import struct
import sys

import pyarrow.parquet as pq
import requests

from fetch import BASE


def get(i):
    path = f"data/train-{i:05d}-of-03388.parquet"
    # Byte bounds provided by the server must exactly match the requested footer.
    url = f"{BASE}/{path}"
    tail = requests.get(
        url + "?layout=tail", headers={"Range": "bytes=-65536"}, timeout=30
    )
    tail.raise_for_status()
    total = int(tail.headers["Content-Range"].split("/")[-1])
    buf = tail.content
    n = struct.unpack("<I", buf[-8:-4])[0]
    if n + 8 > len(buf):
        query = f"{total-n-8}-{total-1}"
        buf = requests.get(
            url + "?layout=" + query, headers={"Range": "bytes=" + query}, timeout=45
        ).content
    f = Path("layout") / f"{i}.pq"
    f.parent.mkdir(exist_ok=True)
    with f.open("wb") as h:
        h.write(b"PAR1")
        h.seek(total - len(buf))
        h.write(buf)
    md = pq.ParquetFile(f).metadata
    stats = []
    for row in range(md.num_row_groups):
        record = {}
        rg = md.row_group(row)
        for col in range(rg.num_columns):
            c = rg.column(col)
            if (
                c.path_in_schema in {"drug", "plate", "cell_line_id", "sample"}
                and c.statistics
            ):
                record[c.path_in_schema] = [c.statistics.min, c.statistics.max]
        stats.append(record)
    log = dict(i=i, total=total, rows=md.num_rows, groups=stats)
    (f.parent / f"{i}.json").write_text(json.dumps(log))
    print(i, total, md.num_row_groups, stats[:1], flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(get, map(int, sys.argv[1:])))
