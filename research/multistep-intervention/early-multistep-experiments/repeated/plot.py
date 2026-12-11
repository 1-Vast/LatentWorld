"""Draw the measured and open-loop trajectories of the two held-out conditions."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

here=Path(__file__).resolve().parent
a,b=[json.loads((here/name).read_text()) for name in ("B1.json","B2.json")]
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(9.2,3.7),sharey=True,layout="constrained")
for ax,n in zip(axes,("2","4")):
    ax.axvspan(0,int(n),color="#e2eaf0",alpha=.8)
    ax.axvline(int(n),color="#758693",ls=":",lw=1)
    ax.plot(range(7),b["observed_mean"][n],color="#141b23",marker="o",label="实测群体均值")
    ax.plot(range(7),a["mean_prediction"][n]["open"],color="#b16237",ls="--",label="只传当前计数")
    ax.plot(range(7),b["mean_prediction"][n]["open"],color="#167284",lw=2.1,label="传递计数、趋势和暴露历史")
    ax.set_title(f"连续暴露 {n} 段后撤除")
    ax.set_xlabel("距共同起点的天数")
    ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("相对起点的对数群体计数")
axes[1].legend(frameon=False,fontsize=8,loc="upper right")
fig.savefig(here/"held-trajectories.png",dpi=160)
