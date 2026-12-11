"""Download the four public library files for the anonymous condition benchmark."""
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

import requests


def main():
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    names = ("GSM8799996_bar_table_full_complete.csv.gz", "GSM8799997_barcodes_screen.tsv.gz",
             "GSM8799997_features_screen.tsv.gz", "GSM8799997_matrix_screen.mtx.gz")

    def get(name):
        target = cache / name
        url = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8799nnn/" + name.split("_")[0] + "/suppl/" + name
        if not target.exists():
            with requests.get(url, stream=True, timeout=(10,60)) as response:
                response.raise_for_status()
                partial = target.with_suffix(".part")
                with partial.open("wb") as f:
                    for block in response.iter_content(1024*1024):
                        f.write(block)
                if "Content-Length" in response.headers:
                    assert partial.stat().st_size == int(response.headers["Content-Length"])
                partial.replace(target)
        row = dict(url=url, n=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        print(name,row["n"],flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(get,names))
    (cache/"files.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
