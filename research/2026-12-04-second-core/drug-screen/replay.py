"""Rebuild cohorts from author tables, refreeze on development studies and compare archives."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

root = Path.cwd()
dest = Path(tempfile.mkdtemp(prefix="replay.",dir=root))
(dest / "raw").symlink_to(root / "raw",target_is_directory=True)
for name in ("prepare.py","rerank.py","audit.py"):
    shutil.copyfile(root / name,dest / name)
os.chdir(dest)
for args in (["prepare.py","sarcoma","lymphoma"],
             ["rerank.py","--freeze","CHLA","A673","sarcoma","lymphoma"],["audit.py"]):
    subprocess.run([sys.executable,*args],check=True)

files = {}
for f in sorted(list(dest.glob("*.npz")) + list(dest.glob("*.json"))):
    orig = root / f.name
    if f.suffix == ".npz":
        a,b = np.load(f),np.load(orig)
        assert set(a.files) == set(b.files)
        for key in a.files:
            x,y = a[key],b[key]
            equal = np.array_equal(x,y,equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x,y)
            assert equal, (f.name,key,x.shape,y.shape)
        files[f.name] = dict(arrays=len(a.files),equal=True)
    else:
        assert f.read_bytes() == orig.read_bytes(),f.name
        files[f.name] = dict(bytes=f.stat().st_size,equal=True)
source = ["sts-full.gz","42003_2025_8652_MOESM2_ESM.xlsx","lym-series.gz",
          "lymphoma-genes.gz","s3-41598_2022_9319_MOESM6_ESM.xlsx","sts.xml","lymphoma.xml"]
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for x in iter(lambda:stream.read(1024*1024),b""):h.update(x)
    return h.hexdigest()
out = dict(directory=str(dest),arrays=sum(v.get("arrays",0) for v in files.values()),
           files=files,sources={n:sha(root/"raw"/n) for n in source},
           protocol_sha256=sha(root/"PROTOCOL.md"))
(root / "replay.json").write_text(json.dumps(out,indent=2))
