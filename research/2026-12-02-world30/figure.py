"""Plot the held clone forecast errors and the fixed-middle negative control."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np


root=Path(__file__).resolve().parent
metrics=json.loads((root/"clone/scores.json").read_text())["means"]
units=json.loads((root/"swap-diagnostic.json").read_text())["units"]
fig,(left,right)=plt.subplots(1,2,figsize=(10.2,4.55),layout="constrained")
left.set_title("D6 branch-contrast error",loc="left",weight="bold")
keys=["previous_open","v0","open","direct_same","mean","geomed"]
labels=["Previous open loop","Round 0","Round 30, open loop","Same settings, direct","Training mean","Training geometric median"]
for y,(key,name) in enumerate(zip(keys,labels)):
    x=metrics[key]
    left.scatter(x,y,s=62,color="#166b70" if key=="open" else "#616876",zorder=3)
    left.text(x+.00023,y,f"{x:.5f}",va="center",fontsize=9)
left.set(yticks=range(len(labels)),yticklabels=labels,xlim=(.699,.7084),ylim=(5.7,-.7),xlabel="RMSE (lower is better)")
left.grid(axis="x",color="#dddddd")
right.set_title("Swap penalty for each held-out clone",loc="left",weight="bold")
def delta(group,key):
    own,other=group["loss"][key]
    return other-own
a=np.array([delta(u,"trained_increment") for u in units])
b=np.array([delta(u,"constant_middle_increment") for u in units])
lo=min(a.min(),b.min())*1.08; hi=max(a.max(),b.max())*1.08
right.plot([lo,hi],[lo,hi],lw=1,color="#a7aaac",ls="--")
right.axvline(0,lw=.7,color="#a7aaac"); right.axhline(0,lw=.7,color="#a7aaac")
right.scatter(a,b,alpha=.75,s=25,color="#1a7380",edgecolor="white",linewidth=.4)
right.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal",xlabel="Swapped minus own RMSE, learned middle",ylabel="Swapped minus own RMSE, constant middle")
for ax in (left,right):
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(root/"held-clones.png",dpi=170)
