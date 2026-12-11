"""Check finished study outputs, time-head transfer scores and the six ten-round ledgers."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote
import numpy as np

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def main():
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for script,args in [("tau/verify.py",[]),("drug/release.py",[]),("drug/verify.py",["--artifacts-only"]),
                        ("pretrain/code/verify.py",[]),("sequence/verify.py",[]),
                        ("attribution/check.py",[]),("bridge/verify.py",[]),("bridge/audit_sequence.py",[]),
                        ("vehicle/verify.py",[])]:
        p=HERE/script
        subprocess.run([sys.executable,"-B",p.name,*args],cwd=p.parent,env=env,check=True)
    series=load("sequence/development.json")["rounds"]
    assert [r["i"] for r in series if r["line"]=="simplify"]==list(range(1,11))
    assert [r["i"] for r in series if r["line"]=="reuse"]==list(range(1,11))
    for result in load("attribution/scores.json")["records"].values():
        assert [r["i"] for r in result["rounds"]]==list(range(11))
    for cohort in ("sctie","pbmc","bmmc","pbmc_transfer","dynavelo_motif"):
        assert list(load(f"pretrain/evidence/{cohort}.json")["arms"])==[f"P{i:02}" for i in range(1,11)]
    for row in load("pretrain/release-manifest.json")["files"]:
        file=HERE/"pretrain"/row["path"]
        assert file.stat().st_size==row["bytes"] and hashlib.sha256(file.read_bytes()).hexdigest()==row["sha256"]
    assert len(re.findall(r"^\d+\. \*\*", (HERE/"tau/REPORT.md").read_text(encoding="utf8"),re.M))==10
    assert len(re.findall(r"^\| \d+ \|", (HERE/"drug/PROTOCOL.md").read_text(encoding="utf8"),re.M))==10
    with np.load(HERE/"drug/panel.npz") as panel,np.load(HERE/"tau/drug-clock.npz") as archive:
        target=panel["target"]
        target=(target-target.mean(1,keepdims=True))/target.std(1,keepdims=True)
        drug=panel["drug"]
        for name,item in load("tau/drug-clock.json")["scores"].items():
            per_well=np.sqrt(np.mean((archive[name]-target)**2,axis=1))
            assert abs(np.mean([per_well[drug==k].mean() for k in np.unique(drug)])-item["drug_macro"])<1e-6
    for protocol,receipt in [("bridge/PROTOCOL.md","bridge/scores.json"),("drug/PROTOCOL.md","drug/stage12.json")]:
        assert hashlib.sha256((HERE/protocol).read_bytes()).hexdigest()==load(receipt)["protocol_sha256"]
    links=0
    for md in HERE.rglob("*.md"):
        for href in re.findall(r"\]\(([^)\n]+)\)",md.read_text(encoding="utf8")):
            dest=unquote(href.split("#")[0].strip("<>"))
            if not dest or "://" in dest:
                continue
            assert (md.parent/dest).is_file(),f"{md.name} -> {dest}"
            links+=1
    print(f"Six ten-round ledgers, five frozen-clock drug baselines and {links} local document links verified.")


if __name__=="__main__":
    main()
