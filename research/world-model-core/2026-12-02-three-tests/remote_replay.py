"""Replay inference and audits on the server, retaining checksummed original evidence."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):h.update(block)
    return h.hexdigest()


def archive():
    records=json.loads((ROOT/"migration-receipt-pending.json").read_text())
    for row in records:
        p=ROOT/row["remote_pretransfer"]
        # Preserve the original bytes for derived archives that will be regenerated.
        target=ROOT/"transferred"/p.name if p.suffix==".npz" and p.parent==ROOT else p
        if target!=p and not target.exists():
            assert sha(p)==row["sha256"]
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(p,target)
        assert target.stat().st_size==row["size"] and sha(target)==row["sha256"]
        row["archived_at"]=str(target)
    (ROOT/"migration-verified.json").write_text(json.dumps(records,indent=2))
    return records


def links():
    research=ROOT/"project/research"
    links={"2026-12-01-server-rollout/inputs/cuomo.npz":"cuomo.npz",
           "2026-12-01-partial-observation/intervals/jerber_means.npz":"jerber.npz",
           "2026-12-02-unpaired-training/fly.npz":"fly.npz","time-and-duration/2026-12-02-time-model/wot.npz":"wot.npz"}
    for name,src in links.items():
        dest=research/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.symlink_to(ROOT/src)


def main():
    os.chdir(ROOT)
    archive()
    links()
    os.environ["LW_RESEARCH_ROOT"]=str(ROOT/"project/research")
    os.environ["LW_ARCH_ROOT"]=str(ROOT/"project/research/2026-12-02-core-integration/architecture")
    scripts=["prepare.py","codec.py","branch.py","increments.py","direct_control.py","larry_get.py","larry_panel.py","clones.py",
             "clone_exchange.py","verify.py"]
    for name in scripts:
        print("running",name,flush=True)
        subprocess.run([sys.executable,"-B",name],check=True)
    import numpy,torch
    (ROOT/"server-replay.json").write_text(json.dumps(dict(host=socket.gethostname(),python=sys.version,
        numpy=numpy.__version__,torch=torch.__version__,scripts=scripts,checks=json.loads((ROOT/"verification.json").read_text())),indent=2))


if __name__=="__main__":main()
