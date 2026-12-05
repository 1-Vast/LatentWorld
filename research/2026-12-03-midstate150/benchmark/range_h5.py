"""Random access to the versioned public OpenProblems HDF5 through HTTPS ranges."""
import io
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

URL = ("https://openproblems-bio.s3.us-east-2.amazonaws.com/public/neurips-2023-competition/"
       "sc_counts_processed.h5ad?versionId=bT1mUW8P6NoIb2uRz_W1dZ9UnzpI5sTv")
LENGTH = 3515260667


class PublicFile(io.RawIOBase):
    def __init__(self, folder, block=131072, url=URL, length=LENGTH):
        self.cache = Path(folder)
        self.cache.mkdir(exist_ok=True)
        self.block = block
        self.url = url
        self.length = length
        self.pos = 0

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence==0 else self.pos+offset if whence==1 else self.length+offset
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.length-self.pos)
        j = 0
        while j < n:
            # Prefer verified-length, atomically published ranges of the same pinned file.
            if self.url == URL:
                whole, index = divmod(self.pos, 8388608)
                segment=Path("source-parts")/f"{whole:04d}"
                size=min(8388608,self.length-whole*8388608)
                if segment.is_file() and segment.stat().st_size==size:
                    take=min(n-j,size-index)
                    with segment.open("rb") as file:
                        file.seek(index)
                        buffer[j:j+take]=file.read(take)
                    j+=take
                    self.pos+=take
                    continue
            page, within = divmod(self.pos, self.block)
            low = page*self.block
            high = min(low+self.block, self.length)-1
            fname = self.cache/str(page)
            if not fname.is_file():
                for attempt in range(3):
                    try:
                        with urlopen(Request(self.url,headers={"Range":f"bytes={low}-{high}"}), timeout=45) as res:
                            if res.status!=206 or res.headers.get("Content-Range")!=f"bytes {low}-{high}/{self.length}":
                                raise OSError(f"unexpected HTTP range {res.status} {res.headers.get('Content-Range')}")
                            payload=res.read(high-low+2)
                        if len(payload)!=high-low+1: raise OSError("truncated range")
                        tmp=self.cache/f"{page}.{os.getpid()}.part"
                        tmp.write_bytes(payload)
                        tmp.replace(fname)
                        break
                    except OSError:
                        if attempt==2: raise
                        time.sleep(attempt+1)
            length=min(n-j,high-low+1-within)
            with open(fname,"rb") as file:
                file.seek(within)
                buffer[j:j+length]=file.read(length)
            j+=length
            self.pos+=length
        return n
