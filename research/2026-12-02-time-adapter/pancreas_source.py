"""Fetch and authenticate the original public H5AD as a Git blob on the server."""
import hashlib
import json
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent
SHA="720aa1de23e31666d17e5193c9c7e6d9fb2bf4c8"
SIZE=52477898


def check(path):
    data=path.read_bytes()
    return len(data)==SIZE and hashlib.sha1(b"blob "+str(SIZE).encode()+b"\0"+data).hexdigest()==SHA


if __name__=="__main__":
    path=ROOT/"inputs/pancreas.h5ad"
    url="https://api.github.com/repos/theislab/scvelo_notebooks/git/blobs/"+SHA
    if not path.exists() or not check(path):
        r=requests.get(url,headers={"Accept":"application/vnd.github.raw+json"},timeout=(15,75))
        r.raise_for_status()
        data=r.content
        if r.headers.get("Content-Type","").startswith("application/json"):
            import base64
            data=base64.b64decode(r.json()["content"])
        tmp=path.with_suffix(".api");tmp.write_bytes(data)
        assert check(tmp)
        tmp.replace(path)
    assert check(path)
    (ROOT/"pancreas-source.json").write_text(json.dumps(dict(source=url,git_blob=SHA,bytes=SIZE,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))
