"""Read observation columns from the public H5AD while the checked full copy transfers."""
import io
import sys
from functools import lru_cache
from pathlib import Path
from urllib.request import Request,urlopen
import h5py


class PublicH5(io.RawIOBase):
    size=2640664779
    block=262144
    url="https://chspctrack.s3.amazonaws.com/cHSPCTrack/cells_with_clone_info.h5ad"
    etag='"0f9a4f81270476b686e7a9237e2a7866-158"'
    def __init__(self):
        self.pos=0
    def seek(self,offset,whence=0):
        self.pos=offset+(self.pos if whence==1 else self.size if whence==2 else 0)
        return self.pos
    def tell(self):
        return self.pos
    @lru_cache(maxsize=300)
    def piece(self,i):
        start=i*self.block;end=min(self.size,start+self.block)-1
        part=Path("counts.parts")/str(start//(8*1024*1024))
        if part.exists():
            with part.open("rb") as f:
                f.seek(start%(8*1024*1024))
                return f.read(end-start+1)
        req=Request(self.url,headers={"Range":f"bytes={start}-{end}","If-Match":self.etag})
        with urlopen(req,timeout=60) as resp:
            assert resp.status==206 and resp.headers["Content-Range"]==f"bytes {start}-{end}/{self.size}"
            return resp.read()
    def readinto(self,buf):
        view=memoryview(buf);copied=0
        while copied<len(view) and self.pos<self.size:
            block,offset=divmod(self.pos,self.block)
            data=self.piece(block)
            n=min(len(data)-offset,len(view)-copied)
            assert n>0
            view[copied:copied+n]=data[offset:offset+n]
            copied+=n;self.pos+=n
        return copied


if __name__=="__main__":
    with PublicH5() as remote, h5py.File(remote,"r") as h:
        print("groups",list(h),flush=True)
        print("obs",list(h["obs"]),flush=True)
        print("var",list(h["var"]),flush=True)
        print("X",dict(h["X"].attrs),flush=True)
        extra="--extra" in sys.argv
        keys=("patient","subject","exp_id","media","culture","matching") if extra else ("clone","donor","day","time","condit","well","plate","batch","type","replic","state","experiment","tag","metacell")
        with h5py.File("additional-metadata.h5" if extra else "observation-metadata.h5","w") as out:
            dest=out.create_group("obs")
            for col in h["obs"]:
                if col!="_index" and any(t in col.lower() for t in keys):
                    obj=h["obs"][col]
                    if isinstance(obj,h5py.Group) and "categories" in obj and "codes" in obj:
                        new=dest.create_group(col)
                        for k in ("categories","codes"):
                            new.create_dataset(k,data=obj[k][:],dtype=obj[k].dtype)
                    elif isinstance(obj,h5py.Dataset):
                        dest.create_dataset(col,data=obj[:],dtype=obj.dtype)
                    print("copied",col,flush=True)
