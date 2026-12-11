"""Read saved day-4 states and independently check their day-6 distributions."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.special import ndtri


VECTORS = np.array([[1., 0.], [0., 1.], [2**-.5, 2**-.5], [2**-.5, -2**-.5]])
LEVELS = ndtri([.1, .25, .5, .75, .9])


def support(source):
    frame = pd.read_csv(source / "metadata.txt.gz", sep="\t")
    barcodes = mmread(source / "clone_matrix.mtx.gz").tocsc()
    single = np.diff(barcodes.indptr) == 1
    code = np.full(len(frame), -1, dtype=int)
    code[single] = barcodes.indices[barcodes.indptr[:-1][single]]
    day = frame["Time point"].to_numpy()
    arm = frame["Cytokine condition"].to_numpy()
    return [Counter(code[single & selected]) for selected in
            (day == 2, (day == 6) & (arm == "G-csf"), (day == 6) & (arm == "M-csf"))]


def restore(state, rule):
    m, c = map(np.asarray, state)
    before_m, before_c = map(np.asarray, rule["start"])
    after_m, after_c = map(np.asarray, rule["target"])
    tran = np.array(rule["advance"])
    return after_m + tran @ (m - before_m), after_c + tran @ (c - before_c) @ tran.T


def quantiles(m, c):
    widths = np.maximum(np.einsum("vj,jk,vk->v", VECTORS, c, VECTORS), 1e-10) ** .5
    return (VECTORS @ m)[:, None] + widths[:, None] * LEVELS


def check(source, directory):
    day2, growth, mono = support(source)
    report = {}
    for mode in ("pca_d2", "pca_all"):
        traces = json.loads((directory / f"{mode}_complete.json").read_text(encoding="utf-8"))
        maximum = 0.
        count = 0
        clones = []
        for fold in traces:
            clones.extend(fold["test_clones"])
            for arm in fold["arms"]:
                single_reference = np.array(arm["laws"]["reference"][1]["target"][1])
                for name, law in arm["laws"].items():
                    first, last = law
                    np.testing.assert_allclose(first["target"][1], last["start"][1], atol=1e-12)
                    m, c = restore(first["start"], first)
                    _, c = restore((m, c), last)
                    np.testing.assert_allclose(c, single_reference, atol=1e-12)
                    for state, expected in zip(arm["cut_states"][name], arm["open"]["models"][name][1]):
                        q = quantiles(*restore(state, last))
                        maximum = max(maximum, float(np.max(abs(q-expected))))
                        count += 1
        assert len(set(clones)) == len(clones) == 44
        assert all(day2[c] and growth[c] and mono[c] for c in clones)
        assert maximum < 1e-9
        report[mode] = {"reloaded_forecasts": count, "max_error": maximum,
                        "day2_sampling": dict(sorted(Counter(day2[c] for c in clones).items())),
                        "g_day6_median": float(np.median([growth[c] for c in clones])),
                        "m_day6_median": float(np.median([mono[c] for c in clones])),
                        "effective_covariance_swaps": np.array([r["nontrivial_covariance_swaps"] for r in traces]).sum(0).tolist()}
    return report


if __name__ == "__main__":
    result = check(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
