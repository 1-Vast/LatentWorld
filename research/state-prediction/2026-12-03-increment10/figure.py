"""Plot the three prespecified paired 48-hour contrasts in the 11 held-out Cuomo cultures."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scores",type=Path);ap.add_argument("out",type=Path);args=ap.parse_args()
    data=json.loads(args.scores.read_text())["cuomo"]["all"]
    groups=sorted(data["groups"]);controls=("sham","same_direct","ridge")
    names=("Skip first update","Matched direct 48 h","64-gene direct ridge")
    fig,axes=plt.subplots(1,3,figsize=(10.2,4.6),sharex=True,sharey=True)
    for j,(ax,ctrl,title) in enumerate(zip(axes,controls,names)):
        d=[data["groups"][g]["rmse"]["open"]-data["groups"][g]["rmse"][ctrl] for g in groups]
        ax.axvline(0,color="#626b72",linewidth=.9)
        ax.hlines(range(11),0,d,color="#bbc4c9",lw=1)
        ax.scatter(d,range(11),color=["#1c5967" if v<0 else "#af562d" for v in d],s=24,zorder=3)
        v=data["contrasts"]["open-"+ctrl]; lo,hi=v["ci95"];mu=v["difference"]
        ax.plot([lo,hi],[11.65,11.65],color="#1a2025",lw=2);ax.scatter([mu],[11.65],s=44,marker="D",color="#1a2025")
        ax.set_title(title,fontsize=11);ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
        ax.tick_params(axis="x",labelsize=9);ax.axhline(10.85,lw=.65,color="#d1d5d8")
    axes[0].set_yticks(list(range(11))+[11.65],[g.replace("expt_","Culture ") for g in groups]+["Mean (95% interval)"],fontsize=9)
    axes[0].invert_yaxis();fig.supxlabel("48 h RMSE difference (two-step minus comparator)",fontsize=10)
    fig.subplots_adjust(left=.17,right=.985,bottom=.15,top=.90,wspace=.14)
    fig.savefig(args.out,dpi=170,bbox_inches="tight");plt.close(fig)
