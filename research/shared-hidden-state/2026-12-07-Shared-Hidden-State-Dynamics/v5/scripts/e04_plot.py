"""Plot E04 optimization and fixed-budget atlas scaling from aggregate evidence."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    records = json.loads(args.summary.read_text(encoding='utf-8'))
    fig, (optimization, scale) = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
    for tag, label, style in [('a2-full-s19', '5k schedule', '-'), ('a2-full-opt20k-s19', '20k schedule', '--')]:
        points = [row for row in records[tag]['curve'] if row['step'] >= 100]
        optimization.plot([r['step'] for r in points], [r['mask_log1p_rmse'] for r in points], style, label=label)
    optimization.set(xscale='log', xlabel='GPU updates (log scale)', ylabel='Held-out masked log1p RMSE', title='Tabula optimization')
    optimization.legend(frameon=False)
    labels = [('a2-100000', '100k'), ('a2-300000', '300k'), ('a2-full', '818k')]
    for index, (arm, _) in enumerate(labels):
        points = [records[f'{arm}-s{seed}']['last']['mask_log1p_rmse'] for seed in (19, 37, 73)]
        scale.scatter(index + np.array([-.09, 0, .09]), points, color='#28698f', s=24, zorder=3)
        scale.plot([index-.16, index+.16], [np.mean(points)]*2, color='#11263b', linewidth=2)
    scale.set(xticks=range(len(labels)), xticklabels=[label for _, label in labels], xlabel='Unique eligible training cells',
              ylabel='Held-out masked log1p RMSE', title='Tabula data scale at 5k updates')
    for ax in (optimization, scale):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
    fig.savefig(args.output, dpi=190)


if __name__ == '__main__':
    main()
