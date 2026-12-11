"""Plot paired 48 h error differences against full RNA ridge on distinct scales."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
scores=json.loads((root/"dynamics/scores.json").read_text())
fig, axes=plt.subplots(1,2,figsize=(9,4.5),layout="constrained")
for ax,(panel,title) in zip(axes,(("cuomo","Cuomo cultures"),("muscle_strict","C2C12 studies"))):
    folds=scores[panel]["folds"]
    names=list(folds)
    def difference(method):
        return np.array([folds[k][method]["rmse"]-folds[k]["ridge"]["rmse"] for k in names])
    old,new=difference("original"),difference("open")
    for i,(before,after) in enumerate(zip(old,new)):
        ax.plot([before,after],[i,i],color="#bec5c6",zorder=1,linewidth=1.3)
    ax.scatter(old,range(len(names)),s=22,facecolors="white",edgecolors="#797f80",label="Original low-rank",zorder=2)
    ax.scatter(new,range(len(names)),s=26,color="#11796d",label="Full dynamics",zorder=3)
    ax.axvline(0,color="#20292b",linestyle="--",linewidth=.9)
    ax.set_yticks(range(len(names)),[k.replace("expt_","") for k in names])
    ax.invert_yaxis()
    ax.set_title(title,loc="left",weight="bold")
    ax.set_xlabel("Two-step RMSE minus full RNA ridge RMSE",fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
axes[0].legend(loc="lower right",frameon=True,fontsize=8)
fig.savefig(root/"paired-errors.png",dpi=180)
