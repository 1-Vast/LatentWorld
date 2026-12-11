"""Read a specific H5AD observation field with shared range cache, without walking other keys."""
import os
import sys
from pathlib import Path
from urllib.request import Request,urlopen
import h5py
from clonal_metadata import PublicH5


class Cached(PublicH5):
    block=65536
    def piece(self,i):
        cache=Path("metadata-pages")
        path=cache/str(i)
        expected=min(self.block,self.size-i*self.block)
        if path.exists() and path.stat().st_size==expected:return path.read_bytes()
        body=super().piece(i)
        if len(body)!=expected:raise IOError("incomplete HDF5 source page")
        tmp=cache/f"{i}.{os.getpid()}.part"
        tmp.write_bytes(body);tmp.replace(path)
        return body


def fetch(field):
    with Cached() as file,h5py.File(file,"r") as h:
        if field not in h["obs"]:
            print(field,"absent",flush=True)
            return
        ds=h["obs"][field]
        with h5py.File(field+".h5.part","w") as out:
            if isinstance(ds,h5py.Dataset):
                out.create_dataset("value",data=ds[:],dtype=ds.dtype)
            else:
                for k in ("categories","codes"):
                    out.create_dataset(k,data=ds[k][:],dtype=ds[k].dtype)
        Path(field+".h5.part").rename(field+".h5")
        print(field,"saved",flush=True)


if __name__=="__main__":
    Path("metadata-pages").mkdir(exist_ok=True)
    fetch(sys.argv[1])
