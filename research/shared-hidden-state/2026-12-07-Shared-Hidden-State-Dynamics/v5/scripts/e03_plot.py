"""Plot training loss and held-out endpoint error for the frozen response arms."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    evidence = Path(__file__).resolve().parents[1] / "evidence" / "optimization_scaling"
    colors = {
        (8, 24): "#333333", (32, 24): "#4477AA", (64, 24): "#228833",
        (128, 24): "#AA3377", (8, 128): "#999933", (128, 128): "#CC3311",
    }
    with (evidence / "curves.tsv").open(newline="") as stream:
        endpoint = { (row["arm"], row["role"]): row for row in csv.DictReader(stream, delimiter="\t")
                     if row["seed"] == "all_seeds" and float(row["fraction"]) == 1.0
                     and row["run"] == "gpu_scaling" }
    training = defaultdict(list)
    for line in (evidence / "optimizer_progress.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["arm"] == "response":
            training[row["tag"]].append(row["objective_pre_update"])
    steps = (100, 1000, 5000, 20000)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for (dimension, width), color in colors.items():
        tags = [f"response_d{dimension}_w{width}_u{step}" for step in steps]
        loss = np.array([training[tag] for tag in tags])
        style = "-" if width == 24 else "--"
        line = dict(color=color, linestyle=style, marker="o", markersize=4, linewidth=1.5)
        axes[0].plot(steps, loss.mean(1), label=f"State {dimension}, width {width}", **line)
        axes[0].fill_between(steps, loss.min(1), loss.max(1), color=color, alpha=0.12, linewidth=0)
        for ax, role in zip(axes[1:], ("development", "historical_dev")):
            rmse = [float(endpoint[tag, role]["predicted_rmse"]) for tag in tags]
            ax.plot(steps, rmse, **line)
    axes[0].set(yscale="log", ylabel="Combined training MSE", title="Representation fit")
    for ax, role, label in zip(axes[1:], ("development", "historical_dev"), ("Development", "Historical")):
        common = float(endpoint["pca", role]["common_rmse"])
        ax.axhline(common, linestyle=":", color="#111111", label="Common reference")
        ax.set(ylabel="Endpoint RNA RMSE", title=label)
        ax.legend(frameon=False, loc="best", fontsize=8)
    for ax in axes:
        ax.set(xscale="log", xlabel="Optimizer updates")
        ax.set_xticks(steps, ["100", "1k", "5k", "20k"])
        ax.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    figure.savefig(evidence / "curves.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
