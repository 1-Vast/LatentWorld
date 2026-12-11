"""List portable model checkpoints, full predictions and source arrays held on the server."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    files = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if rel.parts[0].startswith("deps") or rel.parts[0]=="extra-atac" or path.is_symlink() or not path.is_file(): continue
        if path.suffix not in {".npz",".pt",".gz"}: continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(4<<20),b""): h.update(block)
        files.append(dict(path=rel.as_posix(),bytes=path.stat().st_size,sha256=h.hexdigest()))
    assert sum(row["path"].endswith(".pt") for row in files)==6
    assert all(any(row["path"]==name+"-pred.npz" for row in files) for name in
               ("codec","direct-control","branch","clones","increments","multiome"))
    out=dict(root=str(ROOT),files=files,total_bytes=sum(row["bytes"] for row in files))
    (ROOT/"remote-artifacts.json").write_text(json.dumps(out,indent=2))
    print(len(files),out["total_bytes"])


if __name__=="__main__": main()
