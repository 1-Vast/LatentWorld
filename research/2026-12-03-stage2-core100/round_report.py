"""Render aggregate round decisions; the full per-fold lock stays on the server."""
import json
from pathlib import Path
from response import SPECS

locks=json.loads(Path("results/lock.json").read_text())
kinds=dict(common="共同动作对比", mid="当前中态", change="首段位移", mono="单药共同项／组合动作项",
           origin_mid="起点与中态", bounded="饱和中态", mono_state="单药或组合动作与中态", supported="限幅位移",
           direct_state="起点", shrink="总体收缩")
lines=["# 100 轮开发记录","","每行记录同一项预定尝试在两个面板各 15 个外折中的内部开发结果。每折保留上一轮胜者。损失列为该轮决策后的 15 折均值。IRIS 缺少起点 RNA，起点项的候选改变量为零时，按协议比较收缩并单列次数。","","| 轮 | 候选 | 步长 | 正则 | 肺癌接受折 | 肺癌损失 | IRIS 接受折 | IRIS 损失 | IRIS 回退折 |","|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
for i,(kind,rate,reg) in enumerate(SPECS):
    row=[]
    for panel in ("lung","iris"):
        rr=[r["rounds"][i] for r in locks if r["panel"]==panel]
        row.extend([str(sum(r["keep"] for r in rr)),f'{sum(r["proposed"] if r["keep"] else r["before"] for r in rr)/len(rr):.6f}'])
    lines.append("| "+" | ".join([str(i+1),kinds[kind],str(rate),str(reg),*row,str(sum(r["fallback"] for r in rr))])+" |")
Path("results/ROUNDS.md").write_text("\n".join(lines)+"\n")
