"""Check frozen H5AD schemas by bounded range reads while full files are in transit."""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

import h5py


class Reader(io.RawIOBase):
    def __init__(self, row):
        self.row = row
        self.size = row["lts_bytes"]
        self.pos = self.bytes_read = 0
        self.chunk = lru_cache(maxsize=64)(self.get_chunk)

    def seek(self, offset, whence=0):
        self.pos = (0,self.pos,self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def get_chunk(self, number):
        begin = number*65536
        end = min(begin+65536,self.size)-1
        tag = '"' + self.row["lts_etag"].strip('"') + '"'
        if self.bytes_read > 12*1024**2:
            raise OSError("preflight reached its metadata budget")
        request=Request(self.row["url"], headers={"Range":f"bytes={begin}-{end}","If-Match":tag})
        with urlopen(request,timeout=30) as r:
            if r.status!=206 or r.headers["Content-Range"]!=f"bytes {begin}-{end}/{self.size}":
                raise OSError("invalid range response")
            content=r.read(end-begin+2)
        if len(content)!=end-begin+1:
            raise OSError("truncated range response")
        self.bytes_read+=len(content)
        return content

    def readinto(self, buffer):
        size=min(len(buffer),self.size-self.pos)
        filled=0
        while filled<size:
            c=self.chunk(self.pos//65536)
            offset=self.pos%65536
            n=min(len(c)-offset,size-filled)
            buffer[filled:filled+n]=c[offset:offset+n]
            filled+=n
            self.pos+=n
        return filled


def check(row):
    reader=Reader(row)
    try:
        with h5py.File(reader,"r") as f:
            layer="raw/X" if "raw/X" in f else "X"
            source=f[layer]
            obs=f["obs"]
            cats={}
            for key in ("assay","donor_id"):
                g=obs[key]
                if isinstance(g,h5py.Group) and "categories" in g:
                    values=g["categories"].asstr()[:].tolist()
                    cats[key]=values if key=="assay" else len(values)
            return dict(id=row["dataset_id"],layer=layer,encoding=source.attrs.get("encoding-type"),
                        shape=list(map(int,source.attrs["shape"])),primary_object=type(obs["is_primary_data"]).__name__,
                        **cats,bytes_sampled=reader.bytes_read)
    except Exception as exc:
        return dict(id=row["dataset_id"],error=str(exc),bytes_sampled=reader.bytes_read)
    finally:
        reader.chunk.cache_clear()


if __name__=="__main__":
    root=Path(sys.argv[1])
    sources=json.loads((root/"catalog/candidate-static-assets.json").read_text())["sources"][1:]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(check,sources))
    (root/"catalog/h5ad_preflight.json").write_text(json.dumps(records,indent=2)+"\n")
    for record in records:
        print(record,flush=True)
