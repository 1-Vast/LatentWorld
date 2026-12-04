"""Read bounded ranges of the authors' public donor-day HDF5 files; validate every range."""
from collections import OrderedDict
import io
import re
import requests

BASE="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE305nnn/GSE305370/suppl/"


class RangedFile(io.RawIOBase):
    block=1024*1024

    def __init__(self,donor,day):
        self.url=BASE+f"GSE305370_multiome_donor_{donor}_day_{day}_processed.h5mu"
        self.pos=0
        self.cache=OrderedDict()
        self.session=requests.Session()
        self.transferred=0
        self.size=None
        self.load(0)

    def load(self,key):
        if key not in self.cache:
            start=key*self.block
            end=start+self.block-1 if self.size is None else min(start+self.block,self.size)-1
            for attempt in range(4):
                try:
                    r=self.session.get(self.url+f"?byteblock={key}",headers={"Range":f"bytes={start}-{end}"},
                                       timeout=(12,35))
                    r.raise_for_status()
                    match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers["Content-Range"])
                    a,b,n=map(int,match.groups())
                    assert (a,b)==(start,min(end,n-1)) and len(r.content)==b-a+1
                    assert self.size is None or self.size==n
                    self.size=n
                    self.cache[key]=r.content
                    self.transferred+=len(r.content)
                    break
                except (requests.RequestException,KeyError,AssertionError,AttributeError):
                    if attempt==3:raise
            if len(self.cache)>32:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+offset
        return self.pos
    def readinto(self,buf):
        view=memoryview(buf)
        size=min(len(view),self.size-self.pos)
        done=0
        while done<size:
            key,sub=divmod(self.pos,self.block)
            data=self.load(key); n=min(len(data)-sub,size-done)
            view[done:done+n]=data[sub:sub+n]
            self.pos+=n;done+=n
        return done
    def close(self):
        self.session.close()
        super().close()
