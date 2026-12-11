"""Read-only R3–R7 receipt and split audit; does not train or alter prior outputs."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
d = np.load(HERE/"panel.npz")
receipts = [json.loads((HERE/f"fit-{seed}.json").read_text()) for seed in (7,17,29)]
test = np.flatnonzero(d["labels"]=="test")
train = np.flatnonzero(d["labels"]=="train")
center = d["draws"][train,0].mean((0,1))
rows = []
for receipt in receipts:
    assert np.allclose(receipt["tensor_center"],center,atol=1e-6)
    for mode,record in receipt["models"].items():
        for budget,paths in record["scores"].items():
            for path,units in paths.items():
                if path=="path_gap":
                    continue
                rows.append(dict(seed=receipt["seed"],mode=mode,budget=int(budget),path=path,
                    rmse=float(np.mean([v["rmse"] for v in units.values()])),
                    energy=float(np.mean([v["energy"] for v in units.values()])),
                    std_rmse=float(np.mean([v["std_rmse"] for v in units.values()]))))
summary = {}
for mode in receipts[0]["models"]:
    summary[mode] = {}
    for budget in (16,4):
        summary[mode][budget] = {}
        for path in {r["path"] for r in rows if r["mode"]==mode and r["budget"]==budget}:
            selected=[r for r in rows if r["mode"]==mode and r["budget"]==budget and r["path"]==path]
            summary[mode][budget][path]={m:float(np.mean([r[m] for r in selected])) for m in ("rmse","energy","std_rmse")}
# Independently reconstruct identity groups using csv.DictReader, allowing the
# unnamed first metadata index column.
meta=HERE.parents[1]/"datatset/Cuomo 2020/cell_metadata_cols.tsv"
with meta.open(encoding="utf-8-sig",newline="") as stream:
    reader=csv.reader(stream,delimiter="\t")
    header=next(reader)
    parsed=[dict(zip(["_row_index"]+header,row)) for row in reader]
groups=defaultdict(list)
for row in parsed:
    groups[row["donor"],row["experiment"],row["day"]].append(row)
retained=[(donor,exp) for donor,exp,day in groups if day=="day2" and
          min(len(groups.get((donor,exp,f"day{t}"),[])) for t in range(3))>=16 and
          len(groups.get((donor,exp,"day3"),[]))>=10]
by_experiment=defaultdict(list)
for donor,exp in retained:
    by_experiment[exp].append(donor)
split_id_sets=defaultdict(lambda:defaultdict(set))
for donor,exp in retained:
    split="train" if exp in set(d["experiment"][train]) else "test"
    for day in range(3):
        for record in groups[donor,exp,f"day{day}"]:
            for field in ("donor","experiment","plate_id","sample_id","cell_name"):
                split_id_sets[split][field].add(record[field])
overlap={field:sorted(split_id_sets["train"][field]&split_id_sets["test"][field])
         for field in split_id_sets["train"]}
baseline={arm:float(np.mean(list(values.values()))) for arm,values in receipts[0]["baselines"].items()}
result=dict(split_labels={str(k):int(sum(d["labels"]==k)) for k in np.unique(d["labels"])},
            retained_metadata_pairs=len(retained),donors_by_experiment=dict(by_experiment),
            identity_overlap=overlap,baseline_macro=baseline,summary=summary)
(HERE/"review-numbers.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
print(json.dumps(result,indent=2))
