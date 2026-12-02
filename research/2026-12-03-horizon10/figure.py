"""Draw paired held-group error differences. Error bars use the archived group bootstrap."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
data=json.loads((here/"scores.json").read_text())["studies"]
extra=json.loads((here/"dedicated.json").read_text())
fig,axes=plt.subplots(1,2,figsize=(10.6,4),sharey=True,layout="constrained")
studies=("cuomo","strober","tcell","sleep","rat")
labels=("Cuomo cultures (3)","Cardiac differentiation (13)","T-cell culture (22)","Sleep protocol (14)","Rat blood (6)")
colors=("#247279","#a45230","#596485")
for ax,panel in zip(axes,("temporal","hash")):
    ax.axvline(0,color="#777",lw=1)
    for pos,study in enumerate(studies):
        if panel not in data[study]:continue
        d=data[study][panel]
        for j,(key,title) in enumerate(zip(("direct","ridge","extra"),("Matched direct","Full-gene ridge","Dedicated direct"))):
            if key=="extra":
                v=extra[study+"/"+panel];avg=v["open_minus_direct"];lo,hi=v["ci"]
            else:
                v=d["comparisons"]["open minus "+key];avg=v["mean_difference"];lo,hi=v["paired_group_bootstrap_95ci"]
            y=pos+(j-1)*.18
            ax.plot([lo,hi],[y,y],lw=1.25,color=colors[j])
            ax.scatter(avg,y,s=24,color=colors[j],label=title if pos==1 else None)
    ax.grid(axis="x",alpha=.13);ax.spines[["top","right"]].set_visible(False)
    ax.set_xlabel("Two-step RMSE minus comparator RMSE")
    ax.set_title("Time-varying genes" if panel=="temporal" else "Hash-selected genes")
axes[0].set_yticks(np.arange(5),labels);axes[0].set_ylim(4.5,-.5)
handles,legend=axes[0].get_legend_handles_labels()
fig.legend(handles,legend,loc="outside lower center",ncol=3,frameon=False)
fig.savefig(here/"paired-future.png",dpi=165)
