"""Prepare frozen checkpoint inputs and raw, sample-wise transformed array measurements."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCH = Path(os.environ.get("LW_ARCH_ROOT", ROOT.parent / "2026-12-02-core-integration/architecture"))
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE100nnn/GSE100521/suppl/GSE100521_non-normalized.txt.gz"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array():
    raw = ROOT / GEO.rsplit("/", 1)[1]
    if not raw.exists():
        urllib.request.urlretrieve(GEO, raw)
    with gzip.open(raw, "rt", encoding="utf-8-sig") as f:
        cols = f.readline().strip().split("\t")[1::2]
        probe, values = [], []
        for line in f:
            row = line.rstrip().split("\t")
            probe.append(row[0])
            values.append([float(v) for v in row[1::2]])
    expr = np.log2(np.maximum(1., np.array(values).T))
    expr -= np.median(expr, axis=1, keepdims=True)
    donors, labels = [], []
    for col in cols:
        m = re.fullmatch(r"(nonCF_Subject|CF_Patient) (\d+)_(.+)", col, re.I)
        assert m is not None, col
        donors.append(("H" if m[1].lower().startswith("non") else "C") + m[2])
        labels.append(m[3].strip())
    assert len(set(zip(donors, labels))) == len(cols) == 72
    np.savez_compressed(ROOT / "donors.npz", x=expr.astype("f4"), probe=probe, donor=donors, action=labels)
    return {"url": GEO, "raw_sha256": digest(raw), "units": sorted(set(donors)), "actions": sorted(set(labels))}


def states():
    import torch
    sys.path.insert(0, str(ARCH))
    from compare import panels, Arm, Predictor
    from src.world.compact import CompactPopulationPredictor

    paths = panels()
    archive = {}
    hashes = {}
    with torch.no_grad():
        for name, panel in paths.items():
            x, hours = panel["x"], panel["hours"]
            prefix = name + "_"
            for key in ("group", "rows", "split", "donor"):
                archive[prefix + key] = panel[key]
            archive[prefix + "x"] = x.numpy()
            archive[prefix + "hours"] = hours.numpy()
            for seed in (19, 43):
                path = ARCH / f"{name}-compact-{seed}.pt"
                m = CompactPopulationPredictor.load(path)
                for k, v in m.state_dict().items():
                    archive[f"{name}_{seed}_{k}"] = v.numpy()
                hashes[path.name] = digest(path)
            native = Predictor(Arm("native"), x[panel["split"] == "train"])
            path = ARCH / f"{name}-native-19.pt"
            native.load_state_dict(torch.load(path, weights_only=True))
            native.eval()
            hashes[path.name] = digest(path)
            # These supplementary neural comparisons use the actual production state and step.
            for i in range(x.shape[1]):
                state = native.start(x[:, i], i)
                for j in range(i, x.shape[1]):
                    if j > i:
                        state = native.step(state, hours[j - 1].expand(len(x)))
                    archive[f"{name}_native_{i}_{j}"] = native.output(state, j).numpy()
    np.savez_compressed(ROOT / "development-panels.npz", **archive)
    return hashes


if __name__ == "__main__":
    sources = {"array": array(), "checkpoints": states()}
    (ROOT / "sources.json").write_text(json.dumps(sources, indent=2))
