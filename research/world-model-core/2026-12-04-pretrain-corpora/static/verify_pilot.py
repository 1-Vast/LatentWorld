"""Independently check native training input, split membership, and source RNA values."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, sys.argv[2])
from src.world.data import Archive, GeneStats, audit_transfer

pilot = root / "pilot"
static = Archive(pilot / "static", "static")
stats = GeneStats.fit(static)
temporal = Archive(pilot / "temporal/edges.npz", "endpoint")
audit_transfer(static, temporal)
meta = json.loads((pilot / "index/index.json").read_text())["assets"][0]
audit = {}
with h5py.File(meta["path"]) as h, np.load(pilot / "index" / meta["index"]) as z:
    for role in ("train", "val", "test"):
        ids = static.indices(role)
        source = static.batch(ids[:2], stats, "cpu", cap=8)["source"]
        assert torch.isfinite(source["x"]).all()
        check = ids[np.linspace(0, len(ids)-1, 5).astype(int)]
        err = []
        for i in check:
            column = int(np.flatnonzero(z["cell_rows"][i] >= 0)[-1])
            cell = z["cell_rows"][i, column]
            m = h[meta["layer"]]
            a, b = m["indptr"][cell:cell+2]
            raw = np.bincount(m["indices"][a:b], m["data"][a:b], minlength=meta["source_genes"])
            measured = z["columns"] >= 0
            value = np.log1p(1e4*raw[z["columns"][measured]]/raw[z["rna_columns"]].sum())
            err.append(float(np.abs(value-static.data["source_x"][i, column, measured]).max()))
        assert max(err) < 2e-6
        audit[role] = dict(cells=int(static.data["source_valid"][ids].sum()), bags=len(ids),
                           donors=len(set(static.groups[ids])), source_rows_checked=len(check),
                           max_abs_error=max(err))
panel_digest = hashlib.sha256((root/"catalog/genes.tsv").read_bytes()).hexdigest()
size = sum(f.stat().st_size for f in pilot.rglob("*") if f.is_file())
assert size <= 10_000_000_000
record = dict(static=audit, static_temporal_native_transfer=True, panel_sha256=panel_digest,
              pilot_dataset_file_bytes=size)
(root/"catalog/pilot_verification.json").write_text(json.dumps(record, indent=2)+"\n")
print(json.dumps(record))
