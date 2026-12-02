"""Fetch only the processed, measured multiome matrices used by Stage 1A."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import requests


ROOT = Path(__file__).resolve().parents[1]
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6938nnn"
SC_TIE = [
    (6938498, "2-1", 34_879_899),
    (6938499, "2-2", 44_230_953),
    (6938500, "2-3", 48_368_093),
    (6938501, "4-1", 60_039_686),
    (6938502, "4-2", 52_618_841),
    (6938503, "6-1", 80_449_064),
    (6938504, "6-2", 92_538_714),
]


PBMC = "pbmc_granulocyte_sorted_3k"


def assets():
    for accession, day, size in SC_TIE:
        key = f"GSM{accession}"
        filename = f"{key}_Day_{day}_filtered_feature_bc_matrix.h5"
        yield filename, f"{GEO}/{key}/suppl/{filename}", size, None
    filename = f"{PBMC}_filtered_feature_bc_matrix.h5"
    yield filename, f"https://cf.10xgenomics.com/samples/cell-arc/1.0.0/{PBMC}/{filename}", 41_498_406, None


def digest(path, algorithm):
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def fetch(item):
    filename, url, expected, checksum = item
    final = ROOT / "data" / filename
    part = final.with_suffix(final.suffix + ".part")
    read = final if final.exists() else part
    if read == part:
        with requests.get(url, params={"download": "1"}, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with part.open("wb") as output:
                for chunk in response.iter_content(2**20):
                    if output.tell() + len(chunk) > expected:
                        raise ValueError(f"{filename} exceeded the official size")
                    output.write(chunk)
    if read.stat().st_size != expected:
        raise ValueError(f"{filename} differs from the official size")
    if checksum:
        algorithm, expected_hash = checksum.split(":", 1)
        if digest(read, algorithm) != expected_hash:
            raise ValueError(f"{filename} differs from the official checksum")
    with h5py.File(read, "r") as stored:
        keys = list(stored)
    sha256 = digest(read, "sha256")
    if read == part:
        part.rename(final)
    print(filename, expected, sha256, flush=True)
    return {"file": filename, "url": url, "bytes": expected, "sha256": sha256,
            "source_checksum": checksum, "hdf5_keys": keys}


if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "evidence").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as workers:
        pending = {workers.submit(fetch, item): item for item in assets()}
        receipt = []
        for future, (name, _, _, _) in pending.items():
            try:
                receipt.append(future.result())
            except (OSError, ValueError, requests.RequestException) as exc:
                receipt.append({"file": name, "error": str(exc)})
                print(name, str(exc), flush=True)
    (ROOT / "evidence" / "sources.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if any("error" in row for row in receipt):
        raise SystemExit(1)
