"""Post hoc diagnostic at fixed fitted carry: can changing only phase amplitude help?"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import lsq_linear

from external import TRAIN_SOURCE, normalized


def main():
    folder = Path("locked")
    meta = json.loads((folder / "inputs.json").read_text())
    source = np.load(TRAIN_SOURCE)
    common = meta["common_genes"]
    raw = source["rep_native"][:3, ..., pd.Index(source["genes"]).get_indexer(common)]
    valid = np.isfinite(raw).all(axis=-1)
    ranked = np.full(raw.shape, np.nan)
    ranked[valid] = (rankdata(raw[valid], axis=-1) - 1) / (len(common) - 1)
    records = []
    for panel in ("dynamic", "hash"):
        p = np.load(folder / (panel + ".npz"))
        ref = normalized(np.nanmean(ranked, axis=2)[..., pd.Index(common).get_indexer(p["genes"])]).mean(axis=0)
        cfg = json.loads((folder / (panel + "-config.json")).read_text())["selected"]
        for i, h in ((1, 24), (2, 48)):
            y = np.load(folder / f"{panel}-observed{h}.npy")
            absolute = p["mid_selected" if i == 1 else "selected"]
            base = ref[i] + cfg["carry"] * (p["persistence"] - ref[0])
            direction, target = absolute - base, y - base
            def rmse(row):
                return float(np.linalg.norm(row) / np.sqrt(row.size))
            for j, g in enumerate(meta["queries"]):
                delta, residual = direction[j], target[j]
                norm2 = delta @ delta
                gain = max(0.0, delta @ residual / norm2) if norm2 else 0.0
                cosine = (delta @ residual) / max(np.linalg.norm(delta) * np.linalg.norm(residual), 1e-30)
                two = np.column_stack([p["persistence"][j] - ref[0], delta])
                fit = lsq_linear(two, y[j] - ref[i], bounds=([0., 0.], [1., np.inf]))
                records.append(dict(panel=panel, hour=h, group=g, fixed_carry=cfg["carry"],
                                    base_rmse=rmse(residual), candidate_rmse=rmse(delta - residual),
                                    cosine=float(cosine), oracle_gain=float(gain),
                                    oracle_rmse=rmse(gain * delta - residual),
                                    oracle_carry_and_gain=fit.x.tolist(),
                                    oracle_two_direction_rmse=rmse(two @ fit.x - (y[j] - ref[i]))))
    Path("direction.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
