"""Download the published supplementary workbook in validated byte ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import urllib.request
from zipfile import ZipFile

URL = ("https://pmc-oa-opendata.s3.amazonaws.com/PMC11538343.1/"
       "41467_2024_53837_MOESM8_ESM.xlsx")


def retrieve():
    request = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        size = int(response.headers["Content-Length"])
        etag = response.headers["ETag"]
    root = Path("source-parts")
    root.mkdir(exist_ok=True)
    def part(start):
        finish = min(size,start+131072)-1
        path = root / str(start)
        if path.exists() and path.stat().st_size == finish-start+1:
            return path
        headers = {"Range":f"bytes={start}-{finish}", "If-Match":etag}
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(URL,headers=headers),timeout=45) as r:
                    assert r.status == 206 and r.headers["Content-Range"]==f"bytes {start}-{finish}/{size}"
                    data = r.read()
                assert len(data)==finish-start+1
                path.write_bytes(data)
                return path
            except OSError:
                if attempt==3: raise
                time.sleep(1)
    with ThreadPoolExecutor(max_workers=20) as pool:
        paths=list(pool.map(part,range(0,size,131072)))
    file=Path("breast-complete.xlsx")
    with file.open("wb") as out:
        for path in paths:out.write(path.read_bytes())
    assert file.stat().st_size == size and ZipFile(file).testzip() is None
    print(size,etag,flush=True)


if __name__ == "__main__":
    retrieve()
