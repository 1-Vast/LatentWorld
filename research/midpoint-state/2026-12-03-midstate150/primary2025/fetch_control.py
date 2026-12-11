"""Read selected original row groups containing same-plate vehicle samples."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import pyarrow.parquet as pq
import requests

from fetch import BASE


def one(x):
    i, rgidx = x
    path = Path(f"layout/{i}.pq")
    src = pq.ParquetFile(path)
    rg = src.metadata.row_group(rgidx)
    dest = Path(f"control-{i}-{rgidx}.pq")
    if dest.exists():
        return
    s, e = [], []
    for k in range(rg.num_columns):
        col = rg.column(k)
        off = (
            col.dictionary_page_offset
            if col.has_dictionary_page
            else col.data_page_offset
        )
        s.append(off)
        e.append(off + col.total_compressed_size)
    a, b = min(s), max(e) - 1
    q = f"{a}-{b}"
    url = f"{BASE}/data/train-{i:05d}-of-03388.parquet?dmsorg={q}"
    for t in range(4):
        try:
            resp = requests.get(url, headers={"Range": "bytes=" + q}, timeout=(15, 60))
            resp.raise_for_status()
            assert resp.status_code == 206 and len(resp.content) == b - a + 1
            break
        except Exception:
            if t == 3:
                raise
            time.sleep(2)
    # Different groups of the same sparse source file are disjoint.
    with path.open("r+b") as f:
        f.seek(a)
        f.write(resp.content)
    table = pq.ParquetFile(path).read_row_group(rgidx)
    import pyarrow.compute as pc

    table = table.filter(pc.equal(table["drug"], "DMSO_TF"))
    pq.write_table(table, dest)
    print(i, rgidx, len(table), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, [(1, 15), (1, 16), (3, 6), (3, 7), (4, 26), (4, 27)]))
