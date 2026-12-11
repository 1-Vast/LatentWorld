"""Separate pooled error into group mean and within-group error on identical starts."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(pred, info, keep):
    result = {}
    for repeat, view in np.unique(info[:, :2], axis=0):
        mask = keep & (info[:, 0] == repeat) & (info[:, 1] == view)
        rows = []
        for slot in np.unique(info[mask, 2]):
            err = pred[mask & (info[:, 2] == slot)]
            mean_error = err.mean(axis=0)
            between = np.square(mean_error).mean()
            within = np.square(err - mean_error).mean()
            total = np.square(err).mean()
            np.testing.assert_allclose(between + within, total, rtol=1e-12)
            rows.append([total, between, within])
        result[f"r{repeat}_v{view}"] = np.mean(rows, axis=0).tolist()
    return result


def main(out):
    summary = {}
    with np.load(out / "predictions.npz", allow_pickle=False) as data:
        matched = {tuple(row) for row in data["h12_info"]}
        for horizon in (8, 12):
            tag = f"h{horizon}_"
            info = data[tag + "info"]
            keep = np.array([tuple(row) in matched for row in info])
            assert keep.sum() == len(matched)
            fields = {}
            for method in ("open", "swap", "common", "skip", "direct", "direct_no_clock", "restart"):
                err = data[tag + method] - data[tag + "truth"]
                fields[method] = summarize(err, info, keep)
            summary[str(horizon)] = dict(rows=int(keep.sum()), by_method=fields)
    result = dict(order=["MSE", "squared_group_mean_error", "within_group_error_variance"],
                  strata=["repeat", "view", "starting_slot"], horizons=summary)
    (out / "paired_errors.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
