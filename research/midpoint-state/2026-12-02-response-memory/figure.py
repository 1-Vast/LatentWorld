"""Plot held-clone contrasts and the crossed D4 readout from released scores."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text(encoding="utf8"))

font=next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei")
           if f in {entry.name for entry in font_manager.fontManager.ttflist}),None)
if font:
    plt.rcParams["font.family"]=font
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
                     "font.size":10.5,"savefig.facecolor":"white"})
fig, (ax,bx)=plt.subplots(1,2,figsize=(12.8,4.4),gridspec_kw={"width_ratios":[1.35,1]})
fig.subplots_adjust(left=.135,right=.98,top=.76,bottom=.19,wspace=.46)
fig.suptitle("姐妹克隆的中态保留了多少分支信息？",x=.02,y=.98,ha="left",fontsize=18,weight="bold")
v=read("clone-scores.json")["comparisons"]
extra=read("clone-verification.json")["own_start_peer_change"]["open_minus_swap"]
rows=[("训练平均分支响应",v["common"]),("同预算直达",v["direct"]),("错换整个中态",v["swap_pred"]),
      ("只错换臂间差",v["contrast_swap_pred"]),("保留起点，错换新增变化",extra)]
for i,(_,item) in enumerate(rows):
    lo,hi=item["ci95"]
    col="#A64720" if lo>0 else "#374D62"
    ax.plot([lo,hi],[i,i],color=col,lw=1.8)
    ax.scatter(item["difference"],i,color=col,s=38,zorder=3)
ax.axvline(0,color="#888",ls="--",lw=1)
ax.set_yticks(range(len(rows)),[r[0] for r in rows],fontsize=10)
ax.set_ylim(len(rows)-.5,-.7)
ax.set_xlabel("开环 RMSE 减参照 RMSE（正值表示开环更差）",fontsize=9)
ax.set_title("D6 分支差 · 44 个留出克隆",loc="left",fontsize=12,weight="bold",pad=12)
ax.grid(axis="x",alpha=.14)
rmse=read("cross.json")["complete"]["rmse"]
for i,(key,label,col) in enumerate([("shared","共享第二步","#235F7A"),("ridge","实测 D4→D6 岭读出","#AE612B")]):
    points=[rmse[k+"_"+key] for k in ("pred","real")]
    bx.plot([0,1],points,color=col,marker="o",lw=1.8,ms=6,label=label)
    for j,y in enumerate(points):
        bx.annotate(f"{y:.4f}",(j,y),xytext=(0,8 if i==1 or j==1 else -15),
                    textcoords="offset points",ha="center",color=col,fontsize=9)
bx.axhline(rmse["common"],color="#999",linestyle=":",label="训练平均响应")
bx.set_xlim(-.23,1.23); bx.set_ylim(.662,.700)
bx.set_xticks([0,1],["输入预测 D4 RNA","输入实测 D4 RNA"])
bx.set_ylabel("D6 分支差 RMSE")
bx.set_title("中态与读出交叉对照 · 同一批 15 个克隆",loc="left",fontsize=12,weight="bold",pad=12)
bx.legend(frameon=False,loc="upper left",fontsize=8)
fig.text(.02,.035,"左侧线段为按克隆重抽的描述性 95% 区间。右侧两种 D4 输入均先回到 RNA 坐标，控制额外解码与重编码的影响。",fontsize=9,color="#444")
fig.savefig(root/"clone-state.png",dpi=160)
