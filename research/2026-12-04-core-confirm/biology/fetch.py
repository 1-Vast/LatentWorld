"""Chunk-verified downloads from the same GEO URLs; all raw files remain remote."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

root=Path("reprogramming")
dest=root/"ranges"
dest.mkdir(exist_ok=True)
urls=root.joinpath("urls.txt").read_text().splitlines()


def request(url,lo,hi):
    for i in range(4):
        try:
            r=urlopen(Request(url,headers={"Range":f"bytes={lo}-{hi}"}),timeout=90)
            with r:
                assert r.status==206
                m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers["Content-Range"])
                assert m and (int(m[1]),int(m[2]))==(lo,hi)
                b=r.read()
                assert len(b)==hi-lo+1
                return b,int(m[3])
        except Exception:
            if i==3: raise
            time.sleep(1+i)


def chunk(args):
    url,lo,hi=args
    path=dest/(url.split("/")[-1]+"."+str(lo))
    if not path.exists() or path.stat().st_size!=hi-lo+1:
        b,_=request(url,lo,hi)
        path.write_bytes(b)


def headers(u):
    return u,request(u,0,2)[1]


if __name__=="__main__":
    with ThreadPoolExecutor(8) as p:
        sizes=dict(p.map(headers,urls))
    root.joinpath("lengths.txt").write_text("\n".join(f"{s} {u}" for u,s in sizes.items()))
    tasks=[(u,lo,min(lo+1024**2-1,s-1)) for u,s in sizes.items() for lo in range(0,s,1024**2)]
    with ThreadPoolExecutor(24) as p:
        list(p.map(chunk,tasks))
    complete=root/"complete"
    complete.mkdir(exist_ok=True)
    for u,s in sizes.items():
        name=u.split("/")[-1]
        with complete.joinpath(name).open("wb") as f:
            for lo in range(0,s,1024**2):
                f.write(dest.joinpath(name+"."+str(lo)).read_bytes())
        assert complete.joinpath(name).stat().st_size==s
