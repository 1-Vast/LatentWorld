"""Download the published dense matrix into byte-validated server-side ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import time
import urllib.request


BASE = json.loads(Path("info.json").read_text())["httpLink"] + "/Files/"
BLOCK = 4 * 1024 * 1024


def listed(node):
    if isinstance(node,dict):
        if node.get("type")=="file":
            yield node
        for val in node.values():
            yield from listed(val)
    if isinstance(node,list):
        for val in node:
            yield from listed(val)


def fetch(task):
    filename, total, start = task
    end = min(start+BLOCK,total)-1
    dest = Path("ranges")/filename/str(start)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists() and dest.stat().st_size==end-start+1:
        return
    for i in range(12):
        try:
            base = BASE.replace("https://","http://") if filename.startswith("SC_raw") and i%3!=2 else BASE
            req = urllib.request.Request(base+filename,headers={"Range":f"bytes={start}-{end}","User-Agent":"LatentWorld research"})
            with urllib.request.urlopen(req,timeout=90) as resp:
                assert resp.status==206 and resp.headers["Content-Range"]==f"bytes {start}-{end}/{total}"
                if filename.startswith("SC_raw"):
                    assert resp.headers["ETag"] == '"b1355cb1-65687c458edc0"'
                content = resp.read()
                assert len(content)==end-start+1
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(content)
            os.replace(tmp,dest)
            return
        except Exception:
            if i==11:
                raise
            time.sleep(min(i+1,8))


def main():
    Path("fetch.pid").write_text(str(os.getpid()))
    files = {e["path"]:e["size"] for e in listed(json.loads(Path("study.json").read_text()))}
    names = ("SC_metadata_matrix.txt","SC_raw_counts_matrix.txt")
    for filename in names:
        size = files[filename]
        offsets = list(range(0,size,BLOCK))
        with ThreadPoolExecutor(20) as pool:
            list(pool.map(fetch,[(filename,size,j) for j in offsets]))
        digest = hashlib.sha256()
        path = Path(filename)
        with path.with_suffix(".partial").open("wb") as f:
            for j in offsets:
                b = (Path("ranges")/filename/str(j)).read_bytes()
                digest.update(b)
                f.write(b)
        os.replace(path.with_suffix(".partial"),path)
        assert path.stat().st_size==size
        Path(filename+".json").write_text(json.dumps(dict(url=BASE+filename,bytes=size,sha256=digest.hexdigest()),indent=2))
        print(filename,size,flush=True)


if __name__=="__main__":
    main()
