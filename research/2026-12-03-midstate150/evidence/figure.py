"""Plot matched estimates from two experiments without pooling scales or sources."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make(source, output):
    plates = json.loads((source / "summary.json").read_text())["tests"]["Howard"]["scores"]
    lines = json.loads((source / "source-gate.json").read_text())["lung_by_line"]["open"]["scores"]["primary"]
    blue, orange = "#206884", "#AF542F"
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.1), gridspec_kw={"width_ratios": [1.06, 1]})
    fig.subplots_adjust(left=.08, right=.98, top=.77, bottom=.23, wspace=.36)
    left, right = axes
    centers = np.arange(2)
    for i, (key, label, color) in enumerate((("direct", "Matched direct", blue), ("open", "Predicted midpoint", orange))):
        values = [plates[key][m] for m in ("factual_rmse", "contrast_rmse")]
        bars = left.bar(centers + (i - .5) * .32, values, .30, label=label, color=color)
        left.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    left.set_xticks(centers, ["Single-well\nendpoint", "Between-action\ncontrast"])
    left.set_ylim(0, .48)
    left.set_ylabel("RMSE (log count), lower is better")
    left.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.02, -.39), ncol=2, fontsize=9)
    left.set_title("A   Whole-plate transfer", loc="left", fontsize=13, weight="bold", pad=14)

    for i, (metric, label) in enumerate((("contrast_rmse", "Branch RMSE"), ("regret", "Choice regret"), ("hit", "Best-action hit"))):
        percent = (lines["open"][metric] / lines["common"][metric] - 1) * 100
        right.barh(i, percent, color=orange if metric == "hit" else blue, height=.42)
        right.text(percent-.05, i, f"{percent:.2f}%", ha="right", va="center", fontsize=10)
    right.set_yticks(range(3), ["Branch RMSE  ↓", "Choice regret  ↓", "Best-action hit  ↑"])
    right.invert_yaxis()
    right.axvline(0, color="#78818A", lw=.9)
    right.set_xlim(-1.7, .22)
    right.set_xlabel("Change relative to common drug effect (%)")
    right.set_title("B   Six held-out cell lines", loc="left", fontsize=13, weight="bold", pad=14)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=3)
    fig.text(.08, .93, "Accuracy at the endpoint and utility for comparing actions",
             fontsize=16, weight="bold", ha="left")
    fig.savefig(output, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    make(opts.source, opts.output)
