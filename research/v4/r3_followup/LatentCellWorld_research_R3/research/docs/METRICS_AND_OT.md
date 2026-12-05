# 非配对终点群体评价与 OT 的边界

本目录是独立 NumPy 数值工具，不依赖原 v5 源码或 PyTorch。不包含真实生物数据重训结果。文件 `distribution_metrics.py`、`transport.py` 的数学性质已由 16 项可重复单元测试检查；这只支持数值实现正确性，不证明交互机制有效。

## 评价对象与统一口径

对每个独立供体、切片或严格隔离实验单位，分别取得预测群体和观测终点群体。它们可以具有不同细胞数，**不为前后细胞指定伪配对**。使用相同基因顺序、共同实测面板、表达变换、抽样预算和训练集拟合的距离几何。掩码只允许统一的特征掩码；逐细胞随意改变距离维数不能作为同一概率空间的比较。

`evaluate_populations` 返回均值、协方差和方差 RMSE、Energy V、RBF MMD² V、固定方向 Sliced W1，以及可选的中心化 Energy 形状诊断。原始坐标计算均值与协方差误差；分布距离采用 `EvaluationSpec` 的固定几何。`EvaluationSpec.fit_training` 保存训练档案标识、特征索引、尺度、核带宽和投影种子；评分函数不会利用测试终点重新选择它们。

权重表示有限群体概率质量。指数倾斜得到的非均匀权重可以直接传入，不必先重采样；这样可避免对倾斜分布额外引入 Monte Carlo 噪声。权重 ESS 是分布集中度诊断，不是独立生物重复数。

## RMSE 能回答什么

群体均值 RMSE 为

\[
\sqrt{K^{-1}\sum_k(\hat\mu_k-\mu_k)^2}.
\]

它衡量平均表达终点的位置，不能单独衡量细胞异质性或机制恢复。例子是预测群体 \(\{(1,1),(1,1)\}\) 与真实群体 \(\{(0,2),(2,0)\}\)：均值 RMSE 为零，协方差和分布距离仍不为零。协方差也不能充分区分所有高阶、多峰形状，因此需要分布指标。

如果所有方法使用相同源均值 \(\mu_0\)，则

\[
\mathrm{RMSE}[(\hat\mu-\mu_0)-(\mu-\mu_0)]
=\mathrm{RMSE}(\hat\mu-\mu).
\]

目标 RMSE 与 Δ-RMSE 在这里是同一证据。差分相关性、方向一致性可补充效应形状，但小效应或常数向量时相关性未定义，应记 NA。

## Energy 与 MMD 的估计器

对加权经验分布 \(\hat P=\sum_iw_i\delta_{x_i}\)、\(\hat Q=\sum_jv_j\delta_{y_j}\)，Energy V 为

\[
2\sum_{ij}w_iv_j\|x_i-y_j\|
-\sum_{ii'}w_iw_{i'}\|x_i-x_{i'}\|
-\sum_{jj'}v_jv_{j'}\|y_j-y_{j'}\|.
\]

默认再除以 \(\sqrt K\)，以明确匹配项目中使用的维数归一化口径。它是两个经验概率测度的非负距离，不是无偏总体估计量。U 版本用 \(1-\sum_iw_i^2\) 修正自项，并移除核对角项；其无偏解释要求样本独立同分布、两组独立、权重预先给定或外生，数值可以为负。实现要求调用者显式声明这些条件，否则拒绝 U 估计。

MMD² 使用 \(k(x,y)=\exp[-\|x-y\|^2/(2\sigma^2)]\)。V 版本保留自项对角，U 版本移除对角并使用相应分母。核带宽必须来自训练数据或预先固定，不允许为各模型或测试条件分别优化。MMD 的原始两样本检验结果不能直接移植到相关生成粒子或按细胞伪重复的设计。[1–2]

如果生成残差被强制样本中心化，粒子间已产生依赖。去除对角只能消除对角有限样本项，不能消除非独立粒子带来的偏差；因此不能把此时的 U 版本称作总体 Energy/MMD 的无偏估计。V 版本仍可用作统一预算下的经验群体比较，但应配合独立生成批次重复，并在真正独立生物单位上进行配对比较。中心化 Energy 刻意删除均值差异，仅为形状诊断，不能替代完整终点距离。

## 表达支持约束

log1p(CP10k) 的支持为非负实数。若生成结果为负，报告最小值、负值元素比例、负值细胞比例，**不在评分中偷偷截断**。本实现保留原始分数，并把 `biological_validity` 标为 `outside_declared_support`。即使一个生成臂分数低，也不因此成为合格表达生成器。若研究截断、softplus 或计数似然版本，必须定义为另一个模型臂并重新训练或明确说明后处理，再使用同口径比较。固定程序含有 signed weights 时，程序坐标本身可以为负，此时不能套用非负 RNA 支持，应设 `expected_nonnegative=False`。

## OT 的用途与限制

实现求解

\[
\min_{\Pi\ge0}\langle C,\Pi\rangle+arepsilon\sum_{ij}\Pi_{ij}(\log\Pi_{ij}-1),
\quad\Pi\mathbf1=a,\;\Pi^T\mathbf1=b.
\]

对数域 Sinkhorn 采用固定边缘约束；支持不同样本量、非均匀权重、零质量点、禁止边。最后检查最大行/列边缘误差；超过容差默认抛出 `SinkhornConvergenceError`。即使每个点都有至少一条允许边，整体边约束仍可能不可行，不能用一个看似合理的未收敛矩阵继续实验。[3]

OT 的成本函数和正则项选择了一种群体间耦合，它们不是细胞真实祖先、真实处理前后配对或空间邻接的观测证据。对于同一对边缘分布，许多真实转移都与观测一致；OT 的唯一数值解不等于生物因果可识别性。CellOT 明确采用最小变化原则，并为不同扰动单独学习映射；其跨供体结果不应被解读为未见药物机制组合已获识别。[4]

`barycentric_projection` 只是所选耦合的条件均值，通常缩小异质性，不能当作全部终点分布，更不能当作真实配对监督来证明单细胞命运恢复。未来可以用它构造一个有明确假设的基线，但必须与直接群体分布拟合比较。

Balanced OT 将两组输入分别归一化为质量 1，研究的是条件分布形状。若要研究细胞死亡、扩增和绝对数量，需额外观测、采样校正或增长先验；单细胞文库大小/捕获细胞数不是组织真实质量。Unbalanced OT 将边缘硬约束改为散度惩罚，提供额外建模自由度，但也增加质量变化与采样差异的混淆。本次不实现它，以免在缺乏相应数据时把这个自由度误认为机制。[5–6]

空间图必须由经过单位、切片、平台审计的真实坐标构造。不同切片未配准时，不得把坐标直接加到 OT 成本中，也不得把群体间 OT 连接当作细胞间空间边。可在训练阶段只对可比较的细胞类型/供体等分层构造 OT 约束；无法比较的状态应显式标记，而不是硬配对。

## 建议主要比较

| 目标 | 主读出 | 必要对照/边界 |
|---|---|---|
| 终点位置 | 独立单位宏平均 RNA 均值 RMSE | RNA 平均位移、Ridge/KRR；相同细胞预算 |
| 群体异质性 | 固定面板 Energy V；MMD² 和 Sliced W1 辅助 | 同中心经验残差/高斯残差；报告生成依赖 |
| 机制独立功能 | 原机制与零/随机/置换机制的独立单位配对差 | 冻结其他模块与完整重训两种干预均保留 |
| 跨条件机制复用 | 未见条件/背景划分下的上述效应 | Parse 单刺激只支持跨供体，不支持未见 action |
| 空间增益 | 同一可见基因任务上的预测差 | 真实图、度数/组成匹配重连、简单邻居均值 |

统计单位由设计决定。供体和培养池相连时，严格独立单位是连通分量。对三个种子、数千细胞或多个生成批次做 naive t-test 不能增加独立生物重复。只有足够独立单位时才使用单位级配对 bootstrap；极少单位应逐单位给结果，不宣称稳定总体显著性。

## 最小使用示例

```python
import numpy as np
from distribution_metrics import EvaluationSpec, evaluate_populations
from transport import balanced_sinkhorn

rng = np.random.default_rng(7)
train = rng.lognormal(size=(100, 8))
spec = EvaluationSpec.fit_training(train, training_id="sha256:actual-training-hash")
pred = rng.lognormal(size=(30, 8))
target = rng.lognormal(size=(47, 8))
scores = evaluate_populations(pred, target, spec=spec,
    prediction_sampling="dependent", observed_sampling="unknown")
# An empirical tilting distribution can pass prediction_weights=tilted_weights.
cost = ((pred[:, None, :] - target[None, :, :])**2).mean(axis=-1)
coupling = balanced_sinkhorn(cost, epsilon=0.5)
assert coupling.converged  # numerical feasibility, not identified biology
```

运行验证：`python3 -m unittest discover -s tests -v`。依赖 NumPy；不依赖 SciPy。

## 一手来源

1. Székely & Rizzo. Energy statistics: A class of statistics based on distances. *Journal of Statistical Planning and Inference* 143 (2013), 1249–1272. https://www.sciencedirect.com/science/article/pii/S0378375813000633 ; 可访问原文镜像 https://pages.stat.wisc.edu/~wahba/stat860public/pdf4/Energy/JSPI5102.pdf 。
2. Gretton et al. A Kernel Two-Sample Test. *JMLR* 13 (2012), 723–773. https://jmlr.org/papers/v13/gretton12a.html 。
3. Cuturi. Sinkhorn Distances: Lightspeed Computation of Optimal Transport. *NeurIPS* 2013. https://proceedings.neurips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html 。
4. Bunne et al. Learning single-cell perturbation responses using neural optimal transport. *Nature Methods* 20 (2023). https://www.nature.com/articles/s41592-023-01969-x 。
5. Schiebinger et al. Optimal-transport analysis of single-cell gene expression identifies developmental trajectories in reprogramming. *Cell* (2019). https://pmc.ncbi.nlm.nih.gov/articles/PMC6402800/ 。
6. Chizat, Peyré, Schmitzer & Vialard. Scaling algorithms for unbalanced transport problems. *Mathematics of Computation* 87 (2018), 2563–2609. https://www.ams.org/mcom/2018-87-314/S0025-5718-2018-03303-8/S0025-5718-2018-03303-8.pdf 。
