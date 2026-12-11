"""Display the group-level forecast errors from the archived scoring receipts."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
main=json.loads((here/"main/scores.json").read_text())["metrics"]
blood=json.loads((here/"circadian/strong-scores.json").read_text())
fig,(left,right)=plt.subplots(1,2,figsize=(10.8,4.05),layout="constrained")
labels=["Uniform stage","Hard stage","Prior direct model","Two-step model","Same settings, direct","Known stage"]
values=[main[k]["macro"] for k in ("uniform_origin","hard_origin","history_direct","open","direct_same","oracle_origin")]
for i,(lab,x) in enumerate(zip(labels,values)):
    left.scatter(x,i,color="#096979" if i==3 else "#6b7080",s=48)
    left.text(x+.0006,i,f"{x:.5f}",size=9,va="center")
left.set(yticks=range(6),yticklabels=labels,xlim=(.102,.1345),ylim=(5.55,-.55),
         xlabel="48-hour RNA RMSE (lower is better)",title="Cuomo  |  hidden starting stage")
legend={"direct":"Direct ridge","strong_direct":"Phase + shrinkage, direct","persistence":"Carry origin forward"}
colors=("#7087a0","#16767a","#b05d36")
yy=["V1: fixed genes","V1: rhythmic genes","V3: fixed genes","V3: rhythmic genes"]
for (key,label),color,off in zip(legend.items(),colors,(-.19,0,.19)):
    row=0
    for cohort in ("V1","V3"):
        for panel in ("hash64","rhythmic64"):
            val=blood[cohort][panel]["macro"]
            right.scatter(val["world"]-val[key],row+off,color=color,s=40,label=label if row==0 else None)
            row+=1
right.axvline(0,color="#999999",lw=1)
right.set(yticks=range(4),yticklabels=yy,ylim=(3.65,-.65),xlabel="World RMSE minus comparator RMSE",title="Human blood  |  held-out studies")
right.legend(loc="lower center",bbox_to_anchor=(.5,-.38),ncol=2,frameon=False,fontsize=8)
for ax in (left,right):
    ax.grid(axis="x",alpha=.17);ax.spines[["right","top"]].set_visible(False)
fig.savefig(here/"time-and-future.png",dpi=170)
