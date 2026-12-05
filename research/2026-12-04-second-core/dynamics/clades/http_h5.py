"""Read sparse regions of the original GEO HDF5 using verified HTTP byte ranges."""
import concurrent.futures
import io
import os
from pathlib import Path
import subprocess
import time

URL='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE276nnn/GSE276896/suppl/GSE276896_adata_meta.h5ad'
SIZE=1547687116
PAGE=262144
CACHE=Path('pages')


def fetch(i):
    CACHE.mkdir(exist_ok=True)
    out=CACHE/str(i)
    low=i*PAGE;end=min(low+PAGE,SIZE)-1
    if out.exists() and out.stat().st_size==end-low+1:return out.read_bytes()
    part=CACHE/f'{i}.{os.getpid()}.part'
    header=part.with_suffix('.hdr')
    for n in range(10):
        if out.exists() and out.stat().st_size==end-low+1:return out.read_bytes()
        if n:time.sleep(min(8,2**(n-1)))
        r=subprocess.run(['curl','-fsSL','--connect-timeout','8','--max-time','32',
                          '--range',f'{low}-{end}','-D',str(header),URL+f'?data_page={i}-{os.getpid()}-{n}','-o',str(part)],capture_output=True)
        if r.returncode==0 and part.stat().st_size==end-low+1 and f'content-range: bytes {low}-{end}/{SIZE}' in header.read_text().lower():
            part.replace(out)
            return out.read_bytes()
    raise OSError(f'Could not retrieve page {i}: {r.stderr!r}')


class ByteFile(io.RawIOBase):
    def __init__(self):
        self.pos=0

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,SIZE)[whence]+offset
        return self.pos
    def readinto(self,b):
        value=self.read(len(b));b[:len(value)]=value;return len(value)
    def read(self,size=-1):
        hi=min(self.pos+size,SIZE) if size>=0 else SIZE
        if hi<=self.pos:return b''
        i=self.pos//PAGE;j=(hi-1)//PAGE
        if j>i+2:
            with concurrent.futures.ThreadPoolExecutor(10) as pool:
                chunks=list(pool.map(fetch,range(i,j+1)))
        else:chunks=[fetch(k) for k in range(i,j+1)]
        v=b''.join(chunks)[self.pos-i*PAGE:hi-i*PAGE]
        self.pos=hi
        return v
