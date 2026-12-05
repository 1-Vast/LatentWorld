"""Acquire public GEO series in independently validated HTTP ranges on the server."""
import concurrent.futures as futures
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

GEO="https://ftp.ncbi.nlm.nih.gov/geo/"
FILES={
    "mcf":GEO+"series/GSE149nnn/GSE149428/suppl/GSE149428_Source_Data_File_1_log_cpm_viab.csv.gz",
    "lncap":GEO+"series/GSE149nnn/GSE149428/suppl/GSE149428_Source_Data_File_2_lncap_expression.csv.gz",
    "dream":GEO+"series/GSE51nnn/GSE51068/matrix/GSE51068_series_matrix.txt.gz",
    "platform":GEO+"platforms/GPL13nnn/GPL13667/soft/GPL13667_family.soft.gz",
}


def get(key,url):
    dest=Path("raw")/(key+".verified.gz")
    if not dest.exists():
        probe=Request(url,headers={"Range":"bytes=0-0"})
        with urlopen(probe,timeout=30) as r:
            match=re.fullmatch(r"bytes 0-0/(\d+)",r.headers.get("Content-Range",""))
            if not match:
                raise ValueError(("range unavailable",r.status,r.headers))
            size=int(match[1])
        assert 0<size<55_000_000
        work=Path("raw")/(key+".chunks")
        work.mkdir(exist_ok=True)
        chunk=256*1024
        def piece(start):
            stop=min(size,start+chunk)-1
            name=work/str(start)
            if name.exists() and name.stat().st_size==stop-start+1:
                return name
            for i in range(4):
                try:
                    req=Request(url,headers={"Range":f"bytes={start}-{stop}"})
                    with urlopen(req,timeout=75) as r:
                        if r.headers.get("Content-Range")!=f"bytes {start}-{stop}/{size}":
                            raise ValueError(("wrong range",r.headers.get("Content-Range")))
                        b=r.read()
                    if len(b)!=stop-start+1:raise ValueError("short range")
                    name.write_bytes(b)
                    return name
                except (OSError,ValueError):
                    if i==3:raise
                    time.sleep(1+i)
        with futures.ThreadPoolExecutor(10) as pool:
            parts=list(pool.map(piece,range(0,size,chunk)))
        temp=dest.with_suffix(".verified-part")
        with temp.open("wb") as out:
            for name in parts:out.write(name.read_bytes())
        assert temp.stat().st_size==size
        with gzip.open(temp) as f:
            while f.read(1<<20):pass
        temp.replace(dest)
    return {"source":url,"bytes":dest.stat().st_size,"sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}


if __name__=="__main__":
    with futures.ThreadPoolExecutor(4) as pool:
        jobs={pool.submit(get,k,u):k for k,u in FILES.items()}
        for job in futures.as_completed(jobs):
            key=jobs[job]
            try:
                result=job.result()
                Path("raw",key+"-receipt.json").write_text(json.dumps(result,indent=2))
                print(key,result,flush=True)
            except Exception as exc:
                print(key,repr(exc),flush=True)
