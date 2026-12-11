"""Render held-out forecast scores from the frozen server archive."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
available = {entry.name for entry in font_manager.fontManager.ttflist}
font = next((x for x in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if x in available), None)
if font:
    plt.rcParams["font.family"] = font
scores = json.loads((ROOT / "test.json").read_bytes())
weak = json.loads((ROOT / "weak_time.json").read_bytes())
fig, panels = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
labels = ["训练阶段均值", "起点直达岭回归", "冻结时间转移", "日程中点", "RNA 的 Beta 进度", "最近 RNA 阶段"] if font else [
    "Training stage mean", "Direct ridge", "Frozen transition", "Midpoint", "RNA Beta phase", "Nearest RNA stage"]
if font:
    fig.suptitle("留出群体的未来 RNA 预测", fontsize=16, fontweight="bold")
else:
    fig.suptitle("Forecasting future RNA in held-out populations", fontsize=16)
for ax, (key, title) in zip(panels, [("cuomo", "Cuomo"), ("jerber", "Jerber")]):
    metrics = scores[key]["scores"]
    vals = [metrics[k]["macro"] for k in ("stage_mean", "direct_ridge", "chosen")]
    vals += [weak[key]["methods"][k]["forecast"]["macro"] for k in ("midpoint", "beta_all_days", "nearest_all_days")]
    yy = np.array([6, 5, 4, 2, 1, 0])
    ax.barh(yy, vals, color=["#5d7d96", "#5d7d96", "#18577d", "#bf8e50", "#8c591a", "#bf8e50"], height=.58)
    for y, value in zip(yy, vals):
        ax.text(value + max(vals)*.018, y, f"{value:.3f}", va="center", fontsize=9)
    ax.set(yticks=yy, yticklabels=labels, ylim=(-.7,7.6), xlim=(0, max(vals)*1.23),
           xlabel="未来 RNA 的 RMSE（越低越好）" if font else "Future RNA RMSE (lower is better)", title=title)
    ax.text(.01, 7.0, "起始采样日已知" if font else "Starting day known", transform=ax.get_yaxis_transform(), color="#18577d")
    ax.text(.01, 3.0, "起始采样日未知" if font else "Starting day hidden", transform=ax.get_yaxis_transform(), color="#8c591a")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
fig.savefig(ROOT / "held-out.png", dpi=155, facecolor="white")
