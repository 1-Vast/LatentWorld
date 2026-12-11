"""Display the held PBMC context results for the source-validation-selected model."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    path = Path("kaggle-selected")
    s = json.loads((path/"scores.json").read_text())["scores"]["5000"]
    paired = s["paired-natural"]["by_line"]
    direct = s["direct_origin_drug"]["by_line"]
    compare = json.loads(Path("final-summary.json").read_text())["selected"]["paired_vs_published_scgen"]["paired_minus_scgen_by_type"]
    cells = list(paired)
    labels = [f"{c}   ({paired[c]['n']})" for c in cells]
    y = np.arange(len(cells))
    fig, ax = plt.subplots(1,2,figsize=(8.3,3.7),sharey=True)
    for a, metric, diff, xlabel in zip(ax,["pcc_delta","mse"],["pcc_diff","mse_diff"],
                                       ["RNA change correlation   ↑","Absolute endpoint MSE   ↓"]):
        p = np.array([paired[c][metric] for c in cells])
        d = np.array([direct[c][metric] for c in cells])
        paper = p-np.array([compare[c][diff] for c in cells])
        for i in y:
            a.hlines(i,min(p[i],d[i],paper[i]),max(p[i],d[i],paper[i]),color="#c3c8cf",lw=1.2,zorder=1)
        a.scatter(p,y,label="LatentWorld paired",color="#b84224",marker="o",s=46,zorder=2)
        a.scatter(d,y,label="Same-input direct",color="#165d91",marker="s",s=40,zorder=3)
        a.scatter(paper,y,label="Published scGen",facecolors="none",edgecolors="#43505b",marker="D",s=45,zorder=4)
        a.set_xlabel(xlabel)
        a.grid(axis="x",color="#e1e5e9",lw=.6,zorder=0)
        a.set_axisbelow(True)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.set_ylim(len(y)-.45,-.55)
    ax[0].set_yticks(y,labels)
    ax[0].set_ylabel("Held cell type  (drug conditions)")
    fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.54,.94),
               ncol=3,frameon=False,fontsize=9)
    fig.suptitle("24-hour drug response in five held-out PBMC contexts",x=.54,y=.99,fontsize=13)
    fig.subplots_adjust(left=.19,right=.97,top=.77,bottom=.16,wspace=.18)
    fig.savefig(path/"cell-type-results.png",dpi=180,bbox_inches="tight",facecolor="white")
