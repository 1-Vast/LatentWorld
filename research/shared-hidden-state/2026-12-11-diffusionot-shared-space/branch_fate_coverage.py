"""Record public sample identities for prospective branch-and-fate validation."""
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import requests


SERIES = ("GSE311825", "GSE233766", "GSE221592")


def series_record(accession):
    family = accession[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{family}/{accession}/soft/{accession}_family.soft.gz"
    reply = requests.get(url, timeout=30)
    reply.raise_for_status()
    payload = gzip.decompress(reply.content).decode("utf-8")
    samples = re.findall(r"^\^SAMPLE = (GSM\d+)\s*\n!Sample_title = ([^\r\n]+)", payload, flags=re.M)
    assert len(samples) == payload.count("^SAMPLE = ")
    return {"url": url, "compressed_sha256": sha256(reply.content).hexdigest(),
            "samples": [{"accession": accession, "title": title} for accession, title in samples]}


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        coverage = dict(zip(SERIES, pool.map(series_record, SERIES)))
    fate = coverage["GSE233766"]["samples"]
    assert [sum(s["title"].startswith(key) for s in fate) for key in ("FM02", "FM06", "FM07")] == [4, 2, 2]
    assert len(coverage["GSE311825"]["samples"]) == 6
    stages = [re.fullmatch(r"stage ([IV]+), Rep#([23]), Exp #([123]), (scRNAseq|cell lineage)", s["title"])
              for s in coverage["GSE221592"]["samples"]]
    assert len(stages) == 24 and all(stages)
    print({accession: len(record["samples"]) for accession, record in coverage.items()})
    Path(__file__).with_name("branch_fate_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n",
                                                                    encoding="utf8")


if __name__ == "__main__":
    main()
