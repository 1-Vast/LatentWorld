"""Plot the fixed-baseline pulse-minus-sham contrasts from the three archived summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aggregate_dates import BEAS, IRREGULAR


def curves(folder, group, mapping):
    path = folder / f"transfer_{group}_summary.json"
    fields = json.loads(path.read_text(encoding="utf8"))["fields"]
    if set(fields) != set(mapping):
        raise ValueError(f"{path}: expected the four registered acquisition dates")
    ordered = []
    for field, _ in sorted(mapping.items(), key=lambda item: item[1]):
        fixed = fields[field]["branch"]["evaluated"]["fixed"]
        data = np.asarray([fixed["observed_curve"], fixed["scores"]["state_jump"]["mean_curve"]], float)
        if data.shape != (2, 10) or not np.isfinite(data).all():
            raise ValueError(f"{path}: incomplete ten-minute curve for {field}")
        ordered.append(data[:, 1:])  # The pulse and image have unresolved order in minute zero.
    return np.stack(ordered)


def main(summaries, out):
    mcf = curves(summaries, "irregular", IRREGULAR)
    dates = {date: date for date in BEAS}
    beas = (curves(summaries, "beas1", dates) + curves(summaries, "beas2", dates)) / 2
    minutes = np.arange(1, 10)
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.145, right=.98, top=.88, bottom=.27, wspace=.15)
    for ax, title, day_curves in zip(axes, ("MCF10A", "BEAS-2B"), (mcf, beas)):
        ax.axhline(0, color="#83888d", linewidth=.8, zorder=0)
        for i, row in enumerate(day_curves):
            ax.plot(minutes, row[0], color="#8fa8bc", linewidth=1.1,
                    label="Observed, one date" if i == 0 else None)
        observed, predicted = day_curves.mean(axis=0)
        ax.plot(minutes, observed, color="#173e58", linewidth=2.8, label="Observed, four-date mean")
        ax.plot(minutes, predicted, color="#a84713", linewidth=2.4, linestyle=(0, (4, 2)),
                label="Frozen model, four-date mean")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=13)
        ax.set_xticks(minutes)
        ax.set_xlim(.8, 9.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Pulse − sham change in\nlog(nuclear / whole-frame KTR intensity)", fontsize=10)
    fig.supxlabel("Minutes after pulse or matched sham", y=.135, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.summaries, args.out)
