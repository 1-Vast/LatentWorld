"""Join calibrated chemical IDs to physical wells before evaluating the formal gene panel."""
from pathlib import Path
import json
import numpy as np
from continuation import old

d=np.load(old);w=np.load("/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz")
labels=w["labels"]; index={tuple(v):k for k,v in enumerate(labels)}
assert len(index)==len(labels)
keys=np.array([index[tuple(v)] for v in d["label"]])
source=w["source_id"][keys];mask=w["observed"]
assert (source>=0).all() and len(set(keys))==len(keys)
assert np.array_equal(d["count"],w["n"][keys])
np.savez_compressed("continuation-axis.npz",row=d["row"],vehicle=w["source"][source][:,mask],
                    treated=w["mean"][keys][:,mask],genes=w["genes"][mask],keys=keys)
Path("axis-check.json").write_text(json.dumps(dict(chemical_rows=len(keys),gene_count=int(mask.sum()),
    matched_cell_counts=int(sum(d["count"])),paired=int(len(d["pairs"])),physical_columns=w["fields"].tolist()),indent=2))
