"""Independently verify CTG truth, held coverage, and saved state continuations."""

from collections import Counter
from itertools import product
import json
from math import fsum, log
from pathlib import Path
import re
import sys

import numpy as np

from sheets import rows


def read_rows(workbook):
    results = {}
    for row in rows(workbook):
        if not row or not row[0]:
            continue
        numbers = re.findall(r"(\d+)\s*d\s*[TR]", str(row[0]))
        if len(numbers) not in (3, 4):
            continue
        key = tuple(map(int, numbers)) if len(numbers) == 4 else (*map(int, numbers), 0)
        slices = [row[start:start+3] for start in (1, 4, 7, 10, 13)]
        # The author order is vehicle, AA, BB, AB, BA.
        cell = [fsum(float(v) for v in part if "*" not in str(v)) /
                sum("*" not in str(v) for v in part) for part in slices]
        vehicle, aa, bb, ab, ba = cell
        d = (aa+bb) - (ab+ba)
        result = {"raw": d, "normalized": d / vehicle}
        if min(cell[1:]) > 0:
            result["log"] = (log(aa)+log(bb)) - (log(ab)+log(ba))
        assert key not in results
        results[key] = result
    assert len(results) == 108
    return results


def verify(workbook, directory):
    raw = read_rows(workbook)
    packs = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
    observed_scores = json.loads((directory / "scores.json").read_text(encoding="utf-8"))["folds"]
    scores = {(r["panel_scale"], r["bridge"], r["held_first"], r["model"]): r for r in observed_scores}
    replays = 0
    maximum = 0.
    coverage = Counter()
    for row in packs:
        panel, scale = row["panel_scale"].rsplit("_", 1)
        bridge, exposure = row["bridge"], row["held_first"]
        source_keys = [(first, bridge, *post) for first, post in
                       product(row["first_exposures"], row["last_clocks"])]
        for source in source_keys:
            coverage[panel, scale, exposure != 0, source] += 1
        truth = np.asarray(row["truth"])
        independent = np.array([raw[k][scale] for k in source_keys]).reshape(truth.shape)
        np.testing.assert_allclose(independent, truth, atol=1e-9, rtol=1e-12)
        for model, forecast in row["models"].items():
            expected = scores[row["panel_scale"], bridge, exposure, model]
            error = np.array(forecast) - independent
            np.testing.assert_allclose(np.mean(error ** 2), expected["mse"], atol=1e-9, rtol=1e-12)
        flow = row["signed_flow"]
        next_a = np.array(flow["first_A"]) * np.exp(-flow["rate"] * np.array(flow["duration_remaining"])[:, None])
        next_b = np.array(flow["first_B"]) * np.exp(-flow["rate"] * np.array(flow["duration_remaining"])[:, None])
        resumed = next_a @ np.array(flow["readout"]) - next_b @ np.array(flow["readout"])
        np.testing.assert_allclose(resumed, row["models"]["signed"], atol=1e-9, rtol=1e-12)
        replays += resumed.size
        maximum = max(maximum, float(np.max(abs(resumed - row["models"]["signed"]))))
    assert set(coverage.values()) == {1}
    support = Counter((panel, scale, strict) for panel, scale, strict, _ in coverage)
    return {"scored_rectangles": {f"{p}_{s}_{'strict' if flag else 'primary'}": n
                                   for (p, s, flag), n in sorted(support.items())},
            "saved_replay_count": replays, "saved_replay_max_absolute": maximum}


if __name__ == "__main__":
    checked = verify(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(checked, indent=2) + "\n", encoding="utf-8")
