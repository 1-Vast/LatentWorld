"""Rebuild the complete raw-member analyses in an isolated directory and compare arrays."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np


def main():
    root=Path.cwd()
    out=root/"replay"
    out.mkdir(exist_ok=True)
    for p in [*root.glob("*.member"),*root.glob("*.column.z"),root/"source-index.json",
              root/"FeatureReference_filtered.csv"]:
        dest=out/p.name
        if not dest.exists():dest.symlink_to(p)
    for code in ("prepare.py","model.py","selection.py","verify.py"):
        shutil.copyfile(root/code,out/code)
    os.chdir(out)
    commands=(("prepare.py","pooled"),("model.py","counts-pooled.npz","pooled"),
              ("selection.py","counts-pooled.npz","sel-pooled.json"),
              ("verify.py","pooled","counts-pooled.npz","verification-pooled.json"))
    for args in commands:
        subprocess.run([sys.executable,*args],check=True)
    n=0
    for name in ("counts-pooled.npz","pooled-predictions.npz"):
        a,b=np.load(name),np.load(root/name)
        assert set(a)==set(b)
        for x in a:
            assert np.array_equal(a[x],b[x]),x
            n+=1
    summaries=("source-pooled.json","pooled-scores.json","sel-pooled.json","verification-pooled.json")
    assert all(Path(p).read_bytes()==(root/p).read_bytes() for p in summaries)
    (root/"replay.json").write_text(json.dumps({"identical_arrays":n,"byte_identical_json":len(summaries),
             "files":list(summaries),"pooled_gdna_parts":json.loads(Path("source-pooled.json").read_text())["technical_files"]},indent=2))


if __name__=="__main__":
    main()
