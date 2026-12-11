"""Plot equal-width macro scores calculated from the observed reporter tracks."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
m=json.loads((here/"verification.json").read_text())["macro"]
fig,ax=plt.subplots(figsize=(6.7,3.7),layout="constrained")
for key,label,color,style in [
    ("swap","Exchange predicted changes","#a14d25",":"),
    ("retained","Reuse predicted state","#146759","-"),
    ("direct","Direct endpoint model","#464875","--"),
    ("restart","Restart with measurement","#689145","-.")]:
    ax.plot(range(1,5),m[key],style,lw=2.2,marker="o",ms=4,color=color,label=label)
ax.set(xlabel="Successive measured input slots",ylabel="Reporter RMSE",xticks=[1,2,3,4],ylim=(.062,.114))
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",alpha=.18)
ax.legend(frameon=False,fontsize=8,loc="upper left")
fig.savefig(here/"rollout.png",dpi=180)
