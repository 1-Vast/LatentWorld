"""Build bounded, read-only barcode counts from the two public weekly series."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import io
import json
import re
import time

import pandas as pd
import requests

from rewind_branch_reliability import HERE, fetch


ARTICLE = "https://api.figshare.com/v2/articles/22251223"
EXTRACTION = ("https://raw.githubusercontent.com/arjunrajlaboratory/timemachine/master/"
              "stepOneExtractBarcodes/extractionFun.py")
FIGURE3 = ("https://raw.githubusercontent.com/arjunrajlaboratory/iPSC_Rewind/62d9616/"
           "plotScripts_revision/continuousCulture/20230914_cloneDistributionAcrossTime_exp")
MIB = 2**20


def network(url):
    for retry in range(3):
        try:
            response = requests.get(url, timeout=(12, 50))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if retry == 2:
                raise


def prefix(file, limit):
    size = min(limit, file["size"])
    interval = f"0-{size - 1}"
    headers = {"Range": f"bytes={interval}", "Cache-Control": "no-cache"}
    for retry in range(6):
        try:
            mirror = ("https://ndownloader.figshare.com/files", "https://api.figshare.com/v2/file/download")[retry % 2]
            with requests.Session() as session:
                with session.get(f"{mirror}/{file['id']}", params={"r": time.time_ns()},
                                 allow_redirects=False, timeout=(12, 30)) as redirect:
                    if redirect.status_code not in (302, 303, 307, 308):
                        raise ValueError(f"Unexpected Figshare redirect: {redirect.status_code}")
                    target = redirect.headers["Location"]
                with session.get(target, headers=headers, timeout=(12, 40), stream=True) as response:
                    if (response.status_code != 206
                            or response.headers.get("Content-Range") != f"bytes {interval}/{file['size']}"):
                        raise ValueError(f"Unexpected Figshare range response: {response.status_code}")
                    content = response.raw.read(size)
            if len(content) != size:
                raise ValueError("Incomplete Figshare prefix")
            return content
        except (requests.RequestException, ValueError):
            if retry == 5:
                raise


def extract(block, marker, spikes):
    chunks = []
    with gzip.GzipFile(fileobj=io.BytesIO(block)) as source:
        while True:
            try:
                chunk = source.read1(MIB)
            except EOFError:
                break  # The HTTP range typically ends inside the final gzip member.
            if not chunk:
                break
            chunks.append(chunk)
    raw = b"".join(chunks)
    # Complete unwrapped Illumina FASTQ records have four newline-terminated rows.
    lines = raw.split(b"\n")
    reads = (len(lines) - 1) // 4
    snapshot_counts = {depth: defaultdict(set) for depth in ("full", "first_half")}
    diagnostics = Counter()
    for i in range(reads):
        title, seq, plus, qual = lines[4*i:4*i+4]
        if not title.startswith(b"@") or not plus.startswith(b"+") or len(seq) != len(qual):
            raise ValueError("Unexpected FASTQ record")
        p = seq.find(marker, 4, 40)
        if p == -1:
            continue
        start = p + len(marker)
        if len(seq) < start + 50:
            continue
        barcode = seq[start:start+50]
        umi = seq[:6] if p >= 6 else seq[:p]
        if set(barcode).difference(b"ACGT") or set(umi).difference(b"ACGT"):
            continue
        if min(qual[start:start+50]) < 43:
            continue
        diagnostics["exact_marker_pass"] += 1
        if barcode in spikes:
            diagnostics["spike_reads"] += 1
            continue
        snapshot_counts["full"][barcode].add(umi)
        if i < reads // 2:
            snapshot_counts["first_half"][barcode].add(umi)
    return snapshot_counts, {"complete_reads": reads, **diagnostics}


def load_counts():
    columns = ["library name", "library description", "raw file", "processed file"]
    table, metadata = fetch(42432717)
    rows = pd.read_excel(io.BytesIO(table))
    design = rows.loc[rows.experiment == "continuousCulture", columns].copy()
    design["rep"] = design["library description"].str.extract(r"biol rep (\d+)").astype(int)
    design["week"] = design["library description"].str.extract(r"week (\d+)").astype(int)
    design["kind"] = design["library description"].str.extract(r"split ([AB])")[0].fillna("fibroblast")
    author = network(EXTRACTION)
    marker = re.search(rb"vectorBeforeBarcode = re.compile\(r'\(\?e\)\(([ACGT]+)\)", author)[1]
    figures = {rep: network(FIGURE3 + exp + ".R") for rep, exp in ((1, "1"), (2, "3"))}
    spikes = {rep: {s[:50] for s in re.findall(rb"spikeBC[12]\s*<-\s*['\"]([ACGT]+)", raw)}
              for rep, raw in figures.items()}
    assert all(len(s) == 2 for s in spikes.values())
    files = {x["name"]: x for x in json.loads(network(ARTICLE))["files"]}
    design = design[design["raw file"].str.contains("_L001_")]
    assert len(design) == 24 and not design.duplicated(subset=["rep", "week", "kind"]).any()
    jobs = design.to_dict("records")

    def read(row):
        f = files[row["raw file"]]
        compressed = prefix(f, 14 * MIB)
        counts, quality = extract(compressed, marker, spikes[row["rep"]])
        support = {
            "id": f["id"], "file": f["name"], "file_bytes": f["size"],
            "prefix_bytes": len(compressed), "prefix_sha256": sha256(compressed).hexdigest(),
            "rep": row["rep"], "week": row["week"], "kind": row["kind"], **quality,
        }
        library = {d: Counter({key: len(umis) for key, umis in lib.items()}) for d, lib in counts.items()}
        if (quality["complete_reads"] < 5000 or len(library["full"]) < 50
                or quality.get("exact_marker_pass", 0) / quality["complete_reads"] < .1):
            raise ValueError(f"Insufficient exact barcodes in {f['name']}: {support}")
        return support, library

    source = {
        "metadata": metadata,
        "extraction_script": {"url": EXTRACTION, "sha256": sha256(author).hexdigest()},
        "figure3_scripts": {rep: sha256(raw).hexdigest() for rep, raw in figures.items()},
    }
    data = {depth: {} for depth in ("full", "first_half")}
    with ThreadPoolExecutor(max_workers=4) as p:
        receipt = []
        for note, library in p.map(read, jobs):
            receipt.append(note)
            for depth in library:
                key = note["rep"], note["week"], note["kind"]
                data[depth][key] = library[depth]
            print(note["rep"], note["week"], note["kind"], note["complete_reads"],
                  note["exact_marker_pass"], len(library["full"]), flush=True)
    source["lanes"] = receipt
    return data, source
