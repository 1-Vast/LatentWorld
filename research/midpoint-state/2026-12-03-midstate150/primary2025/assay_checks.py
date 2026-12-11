"""Verify predecision visibility, raw normalization and technical delta stability."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from fit_panel import Panel, PARENT
from drug import build_fold
from verify import pearson


def main():
    p = Panel()
    d = np.load("expression.npz")
    ck = torch.load(
        PARENT / "run/paired-natural.pt", weights_only=True, map_location="cpu"
    )
    original = p.expression.copy()
    held = np.isin(p.cell, p.test_lines) & (p.action != "control")
    old = [build_fold(p, k, ck) for k in p.test_lines]
    p.expression[held] = np.random.default_rng(85).normal(size=p.expression[held].shape)
    fresh = [build_fold(p, k, ck) for k in p.test_lines]
    for a, b in zip(old, fresh):
        assert all(
            np.array_equal(x[1], y[1]) and x[0] == y[0] for x, y in zip(a[0], b[0])
        )
        assert all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))
    p.expression[:] = original
    rng = np.random.default_rng(812)
    halves = {}
    for l in p.test_lines:
        rows = []
        for _ in range(64):
            aa = []
            bb = []
            for k in ["control"] + p.drugs:
                ix = rng.permutation(np.flatnonzero((p.cell == l) & (p.action == k)))
                a, b = np.array_split(ix, 2)
                aa.append(original[a].mean(0, dtype=np.float64))
                bb.append(original[b].mean(0, dtype=np.float64))
            aa = np.stack(aa)
            bb = np.stack(bb)
            rows.append(np.mean(pearson(aa[1:] - aa[:1], bb[1:] - bb[:1])))
        halves[l] = float(np.mean(rows))
    meta = json.loads(Path("panel-meta.json").read_text())
    tokens = (
        pq.read_table("g2.pq").to_pandas().set_index("ensembl_id").token_id.to_dict()
    )
    axis = np.array([tokens[x] for x in d["genes"]])
    zero = {}
    n = 0
    for fname in meta["files"]:
        table = pq.read_table(
            fname, columns=["genes", "expressions", "BARCODE_SUB_LIB_ID"]
        )
        ids = table["BARCODE_SUB_LIB_ID"].to_pylist()
        loc = {b: i for i, b in enumerate(d["barcode"])}
        inside = [(k, loc[b]) for k, b in enumerate(ids) if b in loc]
        errs = []
        for k, idx in inside[:: max(1, len(inside) // 7)][:8]:
            genes = table["genes"][k].as_py()[1:]
            cts = table["expressions"][k].as_py()[1:]
            mapping = dict(zip(genes, cts))
            library = sum(cts)
            xx = np.array([np.log1p(mapping.get(g, 0) * 10000 / library) for g in axis])
            errs.append(float(np.max(np.abs(xx - original[idx]))))
            n += 1
        if errs:
            zero[fname] = max(errs)
    assert max(zero.values()) < 2e-6
    Path("assay-checks.json").write_text(
        json.dumps(
            dict(
                held_treated_cells_replaced=int(held.sum()),
                fit_input_unchanged=True,
                raw_cells_reread=n,
                max_log_count_diff=zero,
                technical_halves_mean_delta_correlation=halves,
                technical_splits=64,
            ),
            indent=2,
        )
    )
    print(halves)


if __name__ == "__main__":
    main()
