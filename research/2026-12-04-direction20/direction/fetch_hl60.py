"""Retrieve two study supplements from NCBI on the authorized compute host."""
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import re
import shutil
import sys
import time
import requests

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193517/suppl/"


def main(folder):
    name = "GSE193517_HL60_memory_seq.h5ad.gz"
    def part(start, end):
        for attempt in range(8):
            try:
                res = requests.get(URL+name+f"?lcw_range={start}&trial={attempt}",headers={"Range":f"bytes={start}-{end}"},timeout=(12,120))
                res.raise_for_status()
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",res.headers.get("Content-Range",""))
                assert match and tuple(map(int,match.groups()[:2]))==(start,end) and len(res.content)==end-start+1
                return int(match.group(3)),res.content
            except (AssertionError,requests.RequestException):
                if attempt==7: raise
                time.sleep(1+attempt)
    n,_ = part(0,0)
    chunks = folder/"ranges";chunks.mkdir(exist_ok=True)
    def transfer(i):
        end = min(i+1048576,n)-1
        path = chunks/str(i)
        if not path.exists() or path.stat().st_size!=end-i+1:
            size,content = part(i,end)
            assert size==n
            tmp=path.with_suffix(".part");tmp.write_bytes(content);tmp.replace(path)
        return path
    with ThreadPoolExecutor(max_workers=12) as pool, (folder/"publisher.gz").open("wb") as stream:
        for path in pool.map(transfer,range(0,n,1048576)):
            stream.write(path.read_bytes())
    with gzip.open(folder/"publisher.gz","rb") as in_f,(folder/"publisher.h5ad").open("wb") as out_f:
        shutil.copyfileobj(in_f,out_f)
    if not (folder/"edges.csv.gz").exists():
        edges = requests.get(URL+"GSE193517_edge_df.csv.gz?lcw_part=0",headers={"Range":"bytes=0-455"},timeout=60)
        edges.raise_for_status()
        assert len(edges.content)==456
        (folder/"edges.csv.gz").write_bytes(edges.content)


if __name__=="__main__":
    main(Path(sys.argv[1]))
