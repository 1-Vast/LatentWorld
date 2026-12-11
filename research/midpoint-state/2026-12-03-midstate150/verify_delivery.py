"""Audit the published light records; heavy raw-data scoring is performed on the server."""
import ast
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def check():
    core, plates, extra = [read(name) for name in ("core/rounds.json","functional/frozen.json","extension50/rounds.json")]
    for fold in {r["fold"] for r in core}:
        rows = [r for r in core if r["fold"] == fold]
        assert {r["round"] for r in rows} == set(range(1,76))
        assert all(r["open"]["max_change"] > 0 and r["direct"]["max_change"] > 0 for r in rows)
    assert len(plates["rounds"]) == len(plates["direct_rounds"]) == 75
    assert len(extra)==3 and all(len(f["rounds"])==50 for f in extra)
    metrics = read("pretrain/metrics.json")
    bridge_weight = read("extension50/lung-selected-receipt.json")["weights"]["sha256"]
    assert metrics["final"]["checkpoints"]["paired-natural.pt"] == bridge_weight
    assert metrics["total_presentations_per_arm"]==27648000
    assert read("evidence/switch-verification.json")["max_difference"] < 1e-8
    assert read("functional/verification.json")["development_comparisons"] == 75
    extensions = {}
    links = 0
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name != "delivery.json")
    for file in files:
        ext = file.suffix.lower()
        extensions[ext] = extensions.get(ext,0) + 1
        if ext == ".py":
            ast.parse(file.read_text(encoding="utf-8-sig"))
        if ext == ".json":
            read(file.relative_to(ROOT))
        if ext != ".md":
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)",file.read_text(encoding="utf-8-sig")):
            if target.startswith(("https://","http://","mailto:","#")):
                continue
            dest = unquote(target.split("#")[0]).strip("<>")
            if dest:
                assert (file.parent/dest).exists(), (file,dest)
                links += 1
    indexes = ["REPORT.md","extension50/REPORT.md","pretrain/metrics.json","benchmark/final-summary.json",
               "primary2025/selected-extra.json","evidence/switch-verification.json","pretrain/ablation.json"]
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in indexes}
    receipt = {"midpoint_development_comparisons":[75,75,50], "direct_development_budget":[75,75,50],
               "files_by_type":extensions, "local_markdown_links_resolved":links, "sha256":hashes}
    (ROOT/"delivery.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")


if __name__=="__main__":
    check()
