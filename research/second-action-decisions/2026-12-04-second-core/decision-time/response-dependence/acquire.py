"""Save the three official O'Neil supplementary files on the compute server."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import urllib.request


def fetch(entry):
    name,file_id,size,digest,url=entry
    dest=Path(name+".source")
    if dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest()==digest:
        return
    candidates=[url,"https://ndownloader.figshare.com/files/"+str(file_id)]
    for candidate in candidates:
        partial=dest.with_suffix(".partial")
        try:
            with urllib.request.urlopen(candidate,timeout=35) as response, partial.open("wb") as f:
                while block:=response.read(512*1024):
                    f.write(block)
            assert partial.stat().st_size==size and hashlib.md5(partial.read_bytes()).hexdigest()==digest
            partial.replace(dest)
            print(name,size,digest,flush=True)
            return
        except Exception as exc:
            print(name,type(exc).__name__,flush=True)
    raise OSError("Unable to validate "+name)


if __name__=="__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,json.loads(Path("download-urls.json").read_text())))
