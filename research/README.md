# LatentCellWorld 未来状态研究

本目录归档 R6 的时间留出实验与 R7 的多步推演实验，对应核心提交 `e7da90d`。真实数据部分提供协议、聚合回执及输入指纹。公开的合成复现可在当前分支直接运行。

| 问题 | 实验结论 |
| --- | --- |
| 现有状态是否带有未来信息？ | 在已知终点阶段的新群体 Cuomo Day 2→3 上，秩 8 的缩秩 Ridge 用正确源状态得到 RMSE 0.29545，用同实验错配源时为 0.31803。源状态加训练平均变化达到 0.25212。这是群体表达读出的证据。 |
| 能否预测训练未见的阶段？ | 全局留出 Cuomo Day 3 时，仿射读出 RMSE 为 0.35993，沿用源状态为 0.34479。Jerber 排除共享供体编码后，R6 的收缩收益未复现。 |
| 能否递推？ | R6 在已知目标阶段的 Cuomo 两步组合验证中，组合标量头的 RMSE 为 0.27030，独立长跨度读出为 0.27073。两者都使用训练侧长跨度标签。R7 的六组合成案例中，绝对轨迹的可支持前缀为一步。共享仿射规律下的参考差分在验证的五步内保持可支持。 |

真实分析使用群体均值和研究侧低维读出。生产编码器的隐状态能否充分保留真实多步时间信息仍待验证。新版接口检查给定仿射律下的训练设计支撑。真实数据上的动态有效性还需用时间留出误差判断。

## 报告与回执

- 2026-12-01 [普通 RNA 群体快照能支持多远的未来预测](2026-12-01-partial-observation/REPORT.md)。四篇论文各五轮实算，另在 Cuomo、Jerber 用不同供体的单步记录检验两步预测。
- 2026-12-01 [预测中间群体能否承接下一次干预](2026-12-01-predictive-state/REPORT.md)。八轮研究包括神经递推接口、真实两步 RNA 预测、整药留出迁移与顺序干预记录核验。
- R6 [时间外推报告](v5/r6_iterations/future/REPORT.md)和[聚合回执](v5/r6_iterations/future/result.json)。
- R7 [多步推演报告](v5/r7_identified_rollout/REPORT.md)、[实验协议](v5/r7_identified_rollout/PROTOCOL.md)和[聚合回执](v5/r7_identified_rollout/result.json)。

## 合成复现

在 `research` 分支的仓库根目录运行以下命令。脚本用六个预设种子重复绝对与差分轨迹、设计补足和误差外包络实验，并核对归档指标。

```bash
python -m pip install -e .
python research/v5/r7_identified_rollout/replay_synthetic.py
```
