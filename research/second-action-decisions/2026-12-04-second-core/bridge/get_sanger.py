"""Fetch fixed byte ranges of the public Sanger counts, checking each response and readback."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import http.client
import json
import os
import sys
import time
from urllib.request import Request,urlopen


URL="https://trynkalab.cog.sanger.ac.uk/3obj/phase2_data_qced_cells_cellCycleScored.mtx.gz"
SIZE=5211165392
ETAG='"f04c72e25cfc8ba666da10a61d31a231-332"'
SIZE_BLOCK=8*1024*1024
FINAL="counts.mtx.gz"


def run(backfill=False):
    final=Path(FINAL)
    if final.exists():
        assert final.stat().st_size==SIZE
        return
    parts=Path("counts.parts");parts.mkdir(exist_ok=True)
    def fetch(i):
        start=i*SIZE_BLOCK;end=min(SIZE,start+SIZE_BLOCK)-1
        path=parts/str(i)
        marker=parts/(str(i)+".sha256")
        if marker.exists() and path.exists() and path.stat().st_size==end-start+1:
            return
        temp=parts/(str(i)+"."+str(os.getpid())+".tmp")
        failures=0
        while not temp.exists() or temp.stat().st_size<end-start+1:
            pos=start+(temp.stat().st_size if temp.exists() else 0)
            stop=min(end,pos+2*1024*1024-1)
            try:
                req=Request(URL,headers={"Range":f"bytes={pos}-{stop}","If-Match":ETAG})
                with urlopen(req,timeout=75) as res:
                    assert res.status==206 and res.headers["Content-Range"]==f"bytes {pos}-{stop}/{SIZE}" and res.headers["ETag"]==ETAG
                    data=res.read(stop-pos+1)
                if not data:
                    raise IOError("empty checked byte range")
                with temp.open("ab") as out:
                    out.write(data)
                failures=0
            except (OSError,http.client.HTTPException):
                failures+=1
                if failures>=12:
                    raise
                time.sleep(min(15,2**min(4,failures)))
        assert temp.stat().st_size==end-start+1
        digest=hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.replace(path)
        marker.write_text(digest)
    n=(SIZE+SIZE_BLOCK-1)//SIZE_BLOCK
    with ThreadPoolExecutor(16 if backfill else 24) as pool:
        list(pool.map(fetch,range(n-1,n//2-1,-1) if backfill else range(n)))
    if backfill:
        return
    h=hashlib.sha256()
    tmp=Path("counts.join.part")
    with tmp.open("wb") as stream:
        for i in range(n):
            data=(parts/str(i)).read_bytes()
            assert hashlib.sha256(data).hexdigest()==(parts/(str(i)+".sha256")).read_text()
            stream.write(data);h.update(data)
        stream.flush();os.fsync(stream.fileno())
    assert tmp.stat().st_size==SIZE
    tmp.rename(final)
    Path("source.json").write_text(json.dumps(dict(url=URL,bytes=SIZE,etag=ETAG,sha256=h.hexdigest(),verified_blocks=n),indent=2))


if __name__=="__main__":
    if "--clonal" in sys.argv:
        URL="https://chspctrack.s3.amazonaws.com/cHSPCTrack/cells_with_clone_info.h5ad"
        SIZE=2640664779
        ETAG='"0f9a4f81270476b686e7a9237e2a7866-158"'
        FINAL="cells_with_clone_info.h5ad"
    run("--backfill" in sys.argv)
