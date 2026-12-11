"""Acquire complete GEO gzip files on the data host using verified byte ranges."""
import concurrent.futures
import gzip
import io
import os
import time
from pathlib import Path

import requests


def download(url, path, size):
    def chunk(k):
        a = k * 262144
        b = min(size, a + 262144) - 1
        for i in range(4):
            try:
                resp = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=(12, 50))
                assert resp.status_code == 206 and len(resp.content) == b-a+1, (resp, len(resp.content))
                return resp.content
            except Exception:
                if i == 3:
                    raise
                time.sleep(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        data = b"".join(pool.map(chunk, range((size + 262143)//262144)))
    assert len(data) == size
    with gzip.open(io.BytesIO(data)) as fp:
        while fp.read(1 << 20):
            pass
    tmp = Path(path+".range.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


if __name__ == "__main__":
    download("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE76nnn/GSE76131/matrix/GSE76131_series_matrix.txt.gz",
             "GSE76131_series_matrix.txt.gz", 4891829)
    download("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/GSE178795/matrix/GSE178795_series_matrix.txt.gz",
             "GSE178795_series_matrix.txt.gz", 4094)
    download("https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/GSE178nnn/GSE178795_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz",
             "GSE178795_TPM.gz", 1253400)
