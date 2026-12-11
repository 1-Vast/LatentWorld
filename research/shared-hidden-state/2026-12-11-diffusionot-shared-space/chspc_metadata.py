"""Read selected observation columns from the public HDF5 without its count matrix."""
from functools import lru_cache
import io
import os

import h5py
import numpy as np
import pandas as pd
import requests

URL="https://chspctrack.s3.amazonaws.com/cHSPCTrack/cells_with_clone_info.h5ad"
SIZE=2640664779


class HTTPRange(io.RawIOBase):
    def __init__(self, size=SIZE, chunk=2**17, url=URL):
        self.size=size
        self.chunk=chunk
        self.url=url
        self.pos=0
        self.session=requests.Session()
        self.etag=None
        self.bytes_received=0

    @lru_cache(maxsize=64)
    def block(self,start):
        end=min(start+self.chunk,self.size)-1
        for attempt in range(3):
            try:
                with self.session.get(self.url+f"?range={start}",headers={"Range":f"bytes={start}-{end}"},
                                      timeout=(12,22),stream=True) as r:
                    if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{self.size}":
                        raise ValueError(f"Unexpected range response at {start}")
                    etag=r.headers.get("ETag") or r.headers["Last-Modified"]
                    data=r.raw.read(end-start+2)
                if self.etag is not None and etag!=self.etag:
                    raise ValueError("Archive version changed between reads")
                if len(data)!=end+1-start:
                    raise OSError("Truncated range")
                self.etag=etag
                self.bytes_received+=len(data)
                return data
            except (requests.RequestException,ValueError,OSError):
                if attempt==2:
                    raise

    def seek(self,offset,whence=os.SEEK_SET):
        start={os.SEEK_SET:0,os.SEEK_CUR:self.pos,os.SEEK_END:self.size}[whence]
        self.pos=start+offset
        if self.pos<0:
            raise ValueError("Invalid seek")
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self,destination):
        start=self.pos
        stop=min(self.size,start+len(destination))
        while self.pos<stop:
            base=(self.pos//self.chunk)*self.chunk
            data=self.block(base)
            stop_at=min(stop,base+len(data))
            destination[self.pos-start:stop_at-start]=data[self.pos-base:stop_at-base]
            self.pos=stop_at
        return self.pos-start

    def close(self):
        self.session.close()
        self.block.cache_clear()
        super().close()


def values(parent,key):
    node=parent[key]
    if isinstance(node,h5py.Group):
        codes=node["codes"][:]
        cat=values(node,"categories")
        return pd.Categorical.from_codes(codes,cat)
    return node.asstr()[:] if node.dtype.kind in "OSU" else node[:]


if __name__=="__main__":
    with HTTPRange() as stream,h5py.File(stream,"r") as h:
        print(list(h["obs"]))
        print(stream.etag,stream.bytes_received)
