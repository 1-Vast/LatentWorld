"""Make the report figure from aggregate receipts only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
s=json.loads((root/"summary.json").read_text())
e=json.loads((root/"sensitivity.json").read_text())
a=json.loads((root/"audit.json").read_text())["Busch"]["normalized_RNA_displacement"]
fig,axes=plt.subplots(1,3,figsize=(12.5,3.8),gridspec_kw={"width_ratios":[1,1.2,1.05]})
sets=[("Early RNA is available","582 held-out clones",
       ["Common","RNA neighbors","RNA ridge","Swapped RNA"],
       [s["CellTag"]["rmse"]["common"],s["CellTag"]["rmse"]["belief"],s["CellTag"]["rmse"]["ridge"],s["CellTag"]["swap"]["wrong"]]),
      ("RNA and ATAC are available","78 held-out clones",
       ["Common","RNA neighbors","RNA + ATAC bins","RNA + ATAC peaks"],
       [s["CellTag_state"]["rmse"]["common"],s["CellTag_state"]["rmse"]["belief"],s["CellTag_joint"]["rmse"]["belief"],e["joint_peak"]["rmse"]["belief"]])]
for ax,(title,sub,labels,values) in zip(axes,sets):
    pos=np.arange(len(labels))[::-1];ax.scatter(values,pos,color=["#70818b","#007a70","#244982","#b15440"],s=50,zorder=3)
    for v,p in zip(values,pos):ax.annotate(f"{v:.4f}",(v,p),xytext=(5,5),textcoords="offset points",fontsize=8)
    ax.set_yticks(pos,labels);ax.set_ylim(-.5,len(pos)-.3);ax.set_xlim(.15,.202)
    ax.set_xlabel("Fate-fraction RMSE");ax.grid(axis="x",alpha=.2);ax.set_title(title+"\n"+sub,loc="left",fontsize=11)
ax=axes[2];f=a["within_observed_mse_fraction"]
ax.barh([1],[f],color="#244982",height=.38);ax.barh([1],[1-f],left=[f],color="#c3d7dd",height=.38)
ax.text(f/2,1,"45.8%",ha="center",va="center",color="white");ax.text((1+f)/2,1,"54.2%",ha="center",va="center")
ax.text(.02,.59,"Within identical inputs",color="#244982",fontsize=9)
ax.text(.02,.39,"Error in the group means",color="#3d555f",fontsize=9)
ax.set_ylim(.19,1.67);ax.set_yticks([]);ax.set_xlim(0,1);ax.set_xticks([0,.5,1],["0","50%","100%"])
ax.set_xlabel("Share of pooled squared RNA error");ax.set_title("Busch, shared parental RNA\n5 held-out clones",loc="left",fontsize=11)
for ax in axes:
    for edge in ["top","right","left"]:ax.spines[edge].set_visible(False)
    ax.tick_params(axis="y",length=0)
fig.tight_layout(w_pad=1.7)
fig.savefig(root/"origin_information.png",dpi=180,bbox_inches="tight")

