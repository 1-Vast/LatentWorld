"""Pick fresh row groups by sample labels and transfer compressed Parquet ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ast
import json
import os
import sys
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from fetch import BASE


def ranges(i, rows):
    path = Path(f"layout/{i}.pq")
    pf = pq.ParquetFile(path)
    out = []
    for r in rows:
        rg = pf.metadata.row_group(r)
        cols = [rg.column(k) for k in range(rg.num_columns)]
        starts = [
            c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
            for c in cols
        ]
        a, b = min(starts), max(
            s + c.total_compressed_size for s, c in zip(starts, cols)
        )
        out.extend((i, r, s, min(s + 1048576, b) - 1) for s in range(a, b, 1048576))
    return out


def grab(job):
    i, rg, a, b = job
    dest = Path(f"layout/{i}.pq")
    receipt = Path("rescore/ranges") / f"{i}-{rg}-{a}-{b}"
    q = f"{a}-{b}"
    if receipt.exists():
        return
    for attempt in range(6):
        try:
            base = os.environ.get("TAHOE_BASE", BASE)
            url = f"{base}/data/train-{i:05d}-of-03388.parquet?extra={q}-{attempt}"
            resp = requests.get(url, headers={"Range": "bytes=" + q}, timeout=(18, 55))
            resp.raise_for_status()
            if (
                resp.status_code != 206
                or resp.headers.get("Content-Range", "").split("/")[0] != "bytes " + q
                or len(resp.content) != b - a + 1
            ):
                raise ValueError("incorrect byte range")
            with dest.open("r+b", buffering=0) as h:
                os.pwrite(h.fileno(), resp.content, a)
            receipt.touch()
            return
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(2 + attempt)


def run(start, stop):
    out = Path("rescore")
    (out / "ranges").mkdir(exist_ok=True, parents=True)
    meta = json.loads(Path("panel-meta.json").read_text())
    sampleinfo = pq.read_table("s2.pq").to_pylist()
    labels = {}
    subjects = meta["test_lines"]
    chosen = [a.split("|")[0] for a in meta["actions"]]
    for v in sampleinfo:
        if v["plate"] != "plate4":
            continue
        if v["drug"] == "DMSO_TF":
            labels[v["sample"]] = "control"
        if v["drug"] in chosen:
            d = ast.literal_eval(v["drugname_drugconc"])
            s = f"{v['drug']}|{d[0][1]:g}uM"
            if len(d) == 1 and s in meta["actions"]:
                labels[v["sample"]] = s
    tasks = {}
    for i in range(start, stop + 1):
        stats = json.loads(Path(f"layout/{i}.json").read_text())["groups"]
        tasks[i] = [
            r
            for r, v in enumerate(stats)
            if v["plate"] == ["plate4", "plate4"]
            and any(v["sample"][0] <= key <= v["sample"][1] for key in labels)
        ]
    jobs = [j for i, rows in tasks.items() for j in ranges(i, rows)]
    print(
        "shards",
        tasks,
        "compressed megabytes",
        sum(j[3] - j[2] + 1 for j in jobs) / 1e6,
        flush=True,
    )
    with ThreadPoolExecutor(18) as pool:
        list(pool.map(grab, jobs))
    for i, rgs in tasks.items():
        if not rgs:
            continue
        batch = pq.ParquetFile(f"layout/{i}.pq").read_row_groups(
            rgs,
            columns=[
                "genes",
                "expressions",
                "sample",
                "cell_line_id",
                "BARCODE_SUB_LIB_ID",
                "plate",
            ],
        )
        valid = pc.and_(
            pc.is_in(batch["sample"], value_set=pa.array(list(labels))),
            pc.is_in(batch["cell_line_id"], value_set=pa.array(subjects)),
        )
        table = batch.filter(valid)
        pq.write_table(table, out / f"{i}.pq")
        print(i, len(table), flush=True)
    (out / f"labels-{start}-{stop}.json").write_text(json.dumps(labels, indent=2))


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
