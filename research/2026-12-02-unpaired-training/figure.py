import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
data=json.loads((root/"scores.json").read_text())
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":9})
fig,(left,right)=plt.subplots(1,2,figsize=(10.9,4.4),gridspec_kw={"width_ratios":[.94,1.25]},layout="constrained")
sim=np.mean([arm["cosine"] for arm in data["alignment"]],axis=0)
ages=["4–8","8–12","12–16"]
left.imshow(sim,vmin=-.55,vmax=.55,cmap="RdBu_r",aspect="auto")
left.set_xticks(range(3),ages)
left.set_yticks(range(5),[f"{g}  {ages[j]} h" for g,j in data["alignment"][0]["queries"]])
left.set_xlabel("实测 ATAC 采集窗（小时）")
left.set_title("留出 RNA 群体与 ATAC 的相似度",loc="left",weight="bold",pad=10)
for i in range(5):
    for j in range(3):
        left.text(j,i,f"{sim[i,j]:.2f}",ha="center",va="center",color="white" if abs(sim[i,j])>.32 else "#151e2a")
styles={"persist":("保留起点","#777777","s"),"last_train":("最后训练窗 RNA 均值","#ae7741","^"),
        "population":("仅 RNA 群体转移","#126d8b","o"),"graph_strata":("加非配对 ATAC 对齐训练","#a73566","D")}
for i,(key,(label,color,marker)) in enumerate(styles.items()):
    values=np.mean([r["rmse"] for r in data["scores"] if r["arm"]==key],axis=(0,1))
    right.scatter(np.arange(3)+(i-1.5)*.09,values,label=label,color=color,marker=marker,s=40)
right.set_xticks(range(3),["8–12 → 12–16\n已见终点窗","12–16 → 16–20\n未见终点窗","8–12 → 16–20\n两步开环"])
right.set_title("预测未来群体 RNA 的误差",loc="left",weight="bold",pad=10)
right.set_ylabel("群体均值 RMSE（越低越好）")
right.set_xlim(-.45,2.45);right.set_ylim(.30,.65)
right.spines[["right","top"]].set_visible(False)
right.grid(axis="y",alpha=.2);right.legend(frameon=False,ncol=2,fontsize=8,loc="upper center")
fig.savefig(root/"alignment-and-future.png",dpi=180)
