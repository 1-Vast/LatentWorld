# 外部研究证据接收记录

用户提供的报告和 43 条证据矩阵来自另一 AI。矩阵中 35 条为既有报告及协议摘要，外部研究自己登记的历史复算、合成检查和光脉冲开发各有独立标记。提交说明提到完整 ZIP，当前附件和归档仅有报告、矩阵及交付说明。以下核对范围涵盖可读的固定源码、既有归档和外部报告口径。 [外部报告](REPORT.md) · [外部证据矩阵](evidence_matrix.csv)

## 核对结果

| 结论 | 证据及取舍 |
| --- | --- |
| 生产递推与终点采样的职责 | 核对了固定 main 提交。rollout 调用 step，step 通过 ProgramAnchoredTransition 更新支持点。终点生成另调用 LatentFlow.sample，其 Heun 时间是生成插值。今后按两条路径分别归因。 [递推入口](https://github.com/1-Vast/LatentWorld/blob/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f/src/world/model.py#L69-L107) · [采样入口](https://github.com/1-Vast/LatentWorld/blob/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f/src/tasks/rna_prediction.py#L80-L116) |
| Cuomo 历史复算 | 外部报告称 100 项完全复算。本次核对了归档数值，两种拆分开环 0.22919947、0.23950221，长程直达均为 0.22670333。它与现存 16 基因历史试验是同一证据，归档时不增加独立样本。 [原始归档](../state-prediction/2026-12-01-partial-observation/intervals/results.json) |
| 两步查询 Gram 压缩 | 外部报告给出的互补日程 RMSE 为 0.13680159，单步为 0.13684600，强直达为 0.13271808。只有两个已曝光留出重复，单步与两步比较方向不一致，候选查询由拟合算子生成。以外部开发失败登记，可停止这套固定二维构造。82 组数组回放及评分属于外部报告结果，独立复核仍需原实现和数组。 [外部方法与结果](REPORT.md) |

## 对当前方向的影响

优先回答信息来源与推进归因。该报告建议的四路信息比较已在项目自己的自然 RNA 和第二动作面板实施。Cuomo/Jerber 在复核基因读出上，实测中态能提供额外信息，但主面板无稳定增益。CHLA9/A673 首次可评第二动作中，本谱系观测相对错配对药效打分有局部收益，选药收益不稳定。这些结果可以直接约束下一轮，重复四路对比本身没有增加假设。 [已有自然 RNA 信息对照](../time-and-dynamics/2026-12-10-predictive-information/rna/REPORT.md) · [已有真实第二动作信息对照](../time-and-dynamics/2026-12-10-predictive-information/action/REPORT.md)

用同一个独立未来读出区分两个可检验缺口。若 \(H\) 为切点前可用历史，\(O\) 为切点新观测，\(S^-=f(H)\) 为仅由历史生成的中态，\(R_X\) 为给定 \(X\) 预测某个真实受支持查询的最优平方风险，则

\[
R_{S^-}-R_H=\mathbb E\|\mathbb E[Y\mid H]-\mathbb E[Y\mid S^-]\|^2,\qquad
R_H-R_{H,O}=\mathbb E\|\mathbb E[Y\mid H,O]-\mathbb E[Y\mid H]\|^2.
\]

第一项衡量历史信号在中态中丢失的部分，第二项衡量切点新观测的增量价值。有限样本、有限读出下估计的是可用读出的风险差。为定位第一项，继续比较同一候选的起点编码和保存的预测中态。结合 \(R_O-R_{H,O}\) 可判断观测更新后仍需保留何种历史。若收益仅来自新观测，开环不以追回该部分为目标。只有真实独立后缀显示可重复的历史响应差，并能定位在编码或共享推进中消失时，才立项补一个状态方向。 [外部信息分解](REPORT.md) · [真实时距分支检验](../shared-hidden-state/2026-12-11-clocked-snapshot-branch/REPORT.md)
