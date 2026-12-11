"""Recompute the earlier cut-to-end metric with predicted-cut subtraction."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archived", type=Path)
    args = parser.parse_args()
    earlier = json.loads((args.archived / "scores.json").read_text())
    correction = {}
    for file in sorted(args.archived.glob("*_to_*.npz")):
        with np.load(file) as archive:
            rows = {}
            for method, original in earlier[file.stem]["scores"].items():
                observed_change = archive["actual"] - archive["real_cut"]
                pred_change = archive[f"prediction_{method}"] - archive[f"cut_{method}"]
                difference = pred_change - observed_change
                wrong = archive[f"prediction_{method}"] - archive["actual"] + (
                    archive[f"cut_{method}"] - archive["real_cut"])
                row = {}
                for name, selector in (("order_panel", slice(0, 64)), ("held_rna", slice(64, None))):
                    prior = original[name]["cut_to_end_change"]
                    assert abs(prior - np.sqrt(np.mean(wrong[:, selector] ** 2))) < 1e-12
                    row[name] = {"archived": prior, "corrected": float(np.sqrt(np.mean(difference[:, selector] ** 2)))}
                rows[method] = row
        correction[file.stem] = rows
    print(json.dumps(correction, indent=2))


if __name__ == "__main__":
    main()
