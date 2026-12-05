"""Fetch and verify the publisher's complete supplementary archive, on the server."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import time
import urllib.request
import zipfile

url="https://pmc-oa-opendata.s3.amazonaws.com/PMC8265171.1/gkab424_supplemental_files.zip"
folder=Path("raw");folder.mkdir(exist_ok=True);size=2712767;block=65536
def get(i):
    a=i*block;b=min(size,a+block)
    for attempt in range(4):
        try:
            req=urllib.request.Request(url,headers={"Range":f"bytes={a}-{b-1}"})
            with urllib.request.urlopen(req,timeout=25) as r:
                assert r.status==206
                data=r.read()
            assert len(data)==b-a
            return data
        except Exception:
            if attempt==3:raise
            time.sleep(1)
with ThreadPoolExecutor(max_workers=10) as pool:
    data=b"".join(pool.map(get,range((size+block-1)//block)))
assert hashlib.md5(data).hexdigest()=="f9265c70a3a9ab02da193b57a0f691bc"
dst=folder/"supplement.zip";dst.write_bytes(data)
with zipfile.ZipFile(dst) as z:
    assert z.testzip() is None
    print(z.namelist())
    for n in z.namelist():
        if n.startswith("Data File S2"):
            print(n,len(z.read(n)));(folder/Path(n).name).write_bytes(z.read(n))
