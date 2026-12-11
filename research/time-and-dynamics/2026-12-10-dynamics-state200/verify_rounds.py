"""Validate phase accounting and build the portable, two-phase experiment ledger."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
traces = []
files = {}
for stage, route, expected in [
    (1,"flow",range(1,51)), (1,"geometry",range(51,101)),
    (2,"query",range(1,61)), (2,"lineage",range(61,101)),
]:
    f = root / f"stage{stage}" / route / "ledger.json"
    if not f.is_file():
        run_directory = "final" if route=="query" else "out"
        f = f.parent / run_directory / f.name
    ledger = json.loads(f.read_text(encoding="utf-8-sig"))
    assert [row["round"] for row in ledger] == list(expected)
    assert all(row["change"] and row["development"] and row["decision"] for row in ledger)
    files[f"stage{stage}/{route}/ledger.json"] = hashlib.sha256(f.read_bytes()).hexdigest()
    for row in ledger:
        r = row["round"]
        label = {"flow":"BC-LFD","geometry":"GG-LDP","query":"FQPS","lineage":row.get("route")}[route]
        traces.append(dict(id=f"{'I' if stage==1 else 'II'}-{r:03d}", stage=stage, method=label, **row))
assert len(set(row["id"] for row in traces)) == 200
for stage in [1,2]:
    assert [row["round"] for row in traces if row["stage"]==stage] == list(range(1,101))
display = ["# 两阶段逐轮索引", "",
           "每行对应一次新开发比较。编号的 I / II 表示研究阶段。变更是提出的候选，父模型、数值、各折接受或回退均见对应账本。", "",
           "[200轮数值总账](ROUNDS.json) · [计数与源文件摘要](rounds_receipt.json)", ""]
for stage in (1,2):
    display.extend([f"## 阶段{stage}", "", "|轮次|路线|提案|", "|---|---|---|"])
    for row in traces:
        if row["stage"] != stage:
            continue
        change = str(row["change"]).replace("|","／").replace("\n"," ")
        display.append(f"|{row['id']}|{row['method']}|{change}|")
    display.append("")
(root/"ROUNDS.md").write_bytes("\n".join(display).encode("utf-8"))
(root/"ROUNDS.json").write_bytes(json.dumps(traces,ensure_ascii=False,indent=1).encode("utf-8"))
receipt = dict(stages={"I":100,"II":100}, source_hashes=files)
(root/"rounds_receipt.json").write_bytes(json.dumps(receipt,indent=1).encode("utf-8"))
