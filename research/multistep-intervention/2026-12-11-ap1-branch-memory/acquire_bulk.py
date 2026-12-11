"""Recover the official GSE311827 normalized matrix and sample metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen


BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311827/"
MATRIX = "GSE311827_log2CPM.txt.gz"
SIZE = 48168181
CHUNK = 8 * 2**20


def fetch_matrix(out):
    url = BASE + "suppl/" + MATRIX
    target = out / MATRIX
    if not target.is_file():
        staging = out / "parts"
        staging.mkdir(exist_ok=True)
        spans = [(start, min(start+CHUNK, SIZE)) for start in range(0, SIZE, CHUNK)]

        def get(interval):
            start, stop = interval
            path = staging / f"{start:09d}.part"
            if not path.is_file():
                header = f"bytes={start}-{stop-1}"
                with urlopen(Request(url, headers={"Range":header, "Accept-Encoding":"identity"}), timeout=70) as f:
                    assert f.status == 206 and f.headers["Content-Range"] == f"{header.replace('=', ' ')}/{SIZE}"
                    data = f.read(stop-start+1)
                    assert len(data) == stop-start
                    path.write_bytes(data)
            assert path.stat().st_size == stop-start
            return path

        with ThreadPoolExecutor(max_workers=4) as ex:
            parts = list(ex.map(get, spans))
        candidate = out / (MATRIX+".part")
        with candidate.open("wb") as f:
            for path in parts:
                with path.open("rb") as block:
                    shutil.copyfileobj(block, f)
        with gzip.open(candidate,"rb") as f:
            while f.read(2**20):
                pass
        candidate.replace(target)
    assert target.stat().st_size == SIZE
    return dict(url=url, bytes=SIZE, sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def fetch_metadata(out):
    name = "GSE311827_family.soft.gz"
    url = BASE + "soft/" + name
    target = out / name
    if not target.is_file():
        with urlopen(url, timeout=45) as f:
            assert f.status == 200
            data = f.read(5 * 2**20 + 1)
        assert len(data) <= 5 * 2**20
        samples = gzip.decompress(data).count(b"^SAMPLE = GSM")
        assert samples == 192, samples
        target.write_bytes(data)
    data = target.read_bytes()
    assert gzip.decompress(data).count(b"^SAMPLE = GSM") == 192
    return dict(url=url, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    members = {"biosample_metadata":fetch_metadata(out), "normalized_matrix":fetch_matrix(out)}
    (out/"bulk_manifest.json").write_text(json.dumps(members,indent=2)+"\n",encoding="utf8")
