# `idea.md` 第四节历史核验

2026 年 12 月 1 日。第四节前三阶段的原始叙述可在相邻项目 `Virtual-Cell-World-Model` 的归档成员 `deepseek/idea.md` 定位。该谱系和 LatentCellWorld v5 有不同的训练代码、度量和划分。归档 SHA‑256 为 `10042f1391698527e32911a7af9a9cb08eba5dff93f86f1222737abe1fa92d9d`。下文档案成员名均相对于该 TAR 根目录。 [idea.md](../../../idea.md#L103) · 归档说明（相邻项目 `Virtual-Cell-World-Model/research/09_parallel_latent_line/README.md`） · 原始归档（相邻项目 `Virtual-Cell-World-Model/research/09_parallel_latent_line/archive.tar.gz`）

证据 A 表示从可用的逐折、培养池、种子、药物或群体关系记录独立汇总，属于对既有预测的数值复核。证据 B 表示原始运行回执和计算源码可核对，但本地缺少逐样本预测或投影记录。证据 C 表示代码属性、模型假设或已规划评价。A 与 B 的生物解释仍取决于各自数据划分和观测单位。 [复算脚本](audit_history.py) · [结果和输入哈希](history-receipt.json)

## 阶段一 · 原始 v0

| 主张 | 核验与适用范围 |
|---|---|
| 掩码预训练、条件转移、用 MMD 匹配潜空间和表达读出 | **B/C。** 归档 `src/training.py` 的 `train_pretrain`（58）、`train_transition`（256）、`_anchored_cell_mean`（205）和 MMD 分支（454）对应实现。MMD 比较未配对群体潜空间分布。`scripts/prepare_panels.py:56` 组织同供体培养池的 D11→D30、D30→D52 快照。`verification.json` 记录 763 基因、按池拆分、随机种子、预测回放最大差 `2.38×10⁻⁷` 和只读源重放最大差 0。 |
| 两个培养池在隐空间有增益，三个 RNA 终点都落后于阶段均值 | **A。** `evidence/records/scores.csv` 的测试、`one_step`、种子 7、`horizon=1`，加 `latent-baselines.json` 的同坐标阶段均值。留出池 9/7/5 只有 18/2/18 条关系。潜状态 RMSE 为 0.05028/0.04584/0.63859，同坐标阶段均值为 0.06946/0.08558/0.34079，所以相对阶段均值胜两池。相对潜状态持久性三池均较低，池 5 差仅 0.00282。目标 RNA RMSE 为 0.22168/0.24338/0.62585，三池均落后于 0.21133/0.21693/0.39318 的阶段均值。池 7 的两个关系共用一个留出培养池。 |
| sci-Plex3 继承时间预测器的五次配对 | **A。** `scores.csv` 的 `drug_transfer` 对 `drug_reset`，逐折逐种子进行测试配对。RNA 位移 Pearson 的增益均为正（0.00921–0.04092），终点 RMSE 只下降 2/5。第 0 折用三个种子，另两个折各用一个种子，五次配对对应三个轮换细胞系留出。每个测试细胞系 12 个关系、六个记录单位。该结果确认细胞背景迁移中的方向差异。整药、化学骨架或功能终点的独立评价需要相应划分和标签。 |

## 阶段二 · 冻结 SE 与源表达旁路

| 留出池 | 关系数 | 阶段均值 | SE＋核岭 | RNA＋核岭 |
|---|---:|---:|---:|---:|
| pool10 | 13 | 0.23006 | 0.19806 | 0.20268 |
| pool11 | 20 | 0.24894 | 0.23912 | 0.23707 |
| pool12 | 17 | 0.50156 | 0.48204 | 0.48444 |
| 等池平均 | 50 | **0.32685** | **0.30641** | **0.30806** |

**A。** 按关系 RMSE 先池内平均，再三池等权。`state-se-verification.json` 给出 SE 各池分数和独立回放最大差 \(7.11\times10^{-15}\)。`confirmation.json` 提供同一 763 基因面板的 RNA 各池数值。训练池 1–7，验证池 8–9，测试池 10–12。原记录描述训练、验证和测试池及供体互斥，每次群体测量用 16–32 个独立细胞。池 10 只有 D30→D52，池 12 只有 D11→D30。测试池在后续研究中已有开发暴露，SE 的预训练语料重叠未从这些回执确认。SE 的宏平均优势为 0.00165，pool11 的排名反向。`paired-donor-check.json` 记录相对阶段均值的 39 位供体删除敏感性，SE 和 RNA 的方向都持续为正。

**A。** 用 `pool-diagnosis_f2.json` 的九条 pool5 D30→D52 逐关系 RMSE 独立取均值，阶段均值 0.183567，加入当前源表达偏移后 0.655316。`scripts/diagnose_pool.py:67` 的实际预测形式为训练同阶段目标均值加查询源偏移，即 \(\bar y_{\rm train}+x-\bar x_{\rm train}\)。这项诊断隔离了表达旁路的影响。该池的组成、尺度或采样偏移可以贡献同样的现象。

## 阶段三 · 群体 token、输出互换和药物残差

**C。** 归档 `src/world/population.py:35` 实现冻结输入 SE 的细胞投影、查询交叉注意力、共享 Transformer、RNA/SE 均值及逐坐标尺度读出。`set_stage`（78）冻结 Stage 1 骨干，给药物编码和残差适配参数训练权限。`src/world/state_interchange.py:30` 实现从实测中点重启，开放分支和重启分支均受真实未来监督。缩小输出距离的附加损失是**停止梯度的单向蒸馏**。`latent-interchange` 对中间 token 再加同类损失。

| Cuomo 真实 D2 读出 | D2 RNA RMSE | 两条路径输出差 |
|---|---:|---:|
| 仅开环训练 | 0.155982 | 0.051899 |
| 两路分别监督 | 0.162161 | 0.014465 |
| 输出互换 | 0.153566 | 0.005486 |
| 输出互换加中间 token 损失 | 0.157824 | 0.003867 |
| 阶段均值 | 0.125147 | — |
| 直接 SE＋核岭 | 0.116162 | — |

**A。** `state-interchange-cuomo.json` 和 `external-20261128/round1-cuomo-latent.json` 分别记录种子 11/29/47。培养级训练 10 组/50 链，验证 2/11，测试 4/22。先在培养内汇总，再等培养和等种子平均。增加中间 token 损失后，`interchange-middle-pairing.json` 的匹配与错配距离分别为 0.028277 与 0.028342，匹配胜率 0.5333。未加入该损失时分别为 1.396407 与 1.396410。数值高度接近，且不同模型所学 token 尺度会影响距离。输出路径的一致性改善和真实端点精度应分别报告。

**A/B。** `scripts/continuation_population_ablation.py` 的配对比较使用 A549 已处理 24 小时的 16 细胞群体，预测独立取样的 72 小时群体。训练/验证/测试为 32/8/7 个化合物，双向重复各测试 27 条关系，训练/验证来自另一个重复。逐药 CSV `evidence/records/external-20261128/round23-continuation-test-by-drug.csv` 重算 `residual_joint` 0.796535、`residual_split` 0.795594，差 0.000941。`basis_joint` 为 0.778937，持久性为 0.205753。用载体漂移作锚后，校准残差 0.225281，纯车辆漂移 0.225283。结果支持药物和剂量分开编码是保留的比较臂。它与药物残差的重要性是不同问题。`evidence/records/condition-specificity/neural-contrast.csv` 的固定车辆、24 小时时点对照，联合/双分支的换药 skill 分别为 0.004145/0.004687，换剂量为 −0.030397/−0.027896。

**B。** `drug-basis-projection.json` 的 28.362%/97.553% 来自 `measured_response_change`，即 \((z_{72,\mathrm{treated}}-z_{72,\mathrm{vehicle}})-(z_{24,\mathrm{treated}}-z_{24,\mathrm{vehicle}})\) 在**冻结群体 token 坐标**中的实测能量投影。`scripts/drug_basis_projection.py` 用真实目标来评估两个秩 4 子空间。历史回执包含 7 个测试药、54 条条件和三个种子。训练静态群体主轴也达到 96.459%，仅比训练药物变化的 97.553% 低 1.093 个百分点。另一读出 `measured_endpoint_response` 是 29.092%/97.076%。这两种量都支持报告表示覆盖范围。逐条件 `queries.csv` 及输入向量未找到可用本地归档，本轮只核对代码和汇总回执。车辆行可按种子与重复复算。直接持久性 0.19933，冻结自然转移 0.79767，加回真实早期表达的锚定转移 0.58212。

## 阶段四 · 当前四项实现属性及边界

| 属性 | 当前实现与反证 |
|---|---|
| 编码器与固定程序 | **C。** `GeneEncoder` 从 RNA 可见基因计算固定程序并拼接学习残差。缺测时按可见权重重归一化，因此跨面板比较需要共同可观测坐标。预训练的重建和掩码监督属于静态任务。Phase IV-R2 的四个真实未来设置中，项目自训表示均落后于 RNA＋KRR，固定真实程序与随机固定程序差异小。 [编码器](../../../src/world/encoder.py#L50) · [程序投影](../../src/world/programs.py#L29) · R2（本地 `research/phase4_r2/REPORT.md`） |
| 自身、邻域及条件转移 | **C。** `ProgramAnchoredTransition` 区分相对参考动作的自身与可选邻域通道。显式空间效应的训练要求源和目标的实测空间图。`AffinePopulationTransition` 是另一个可选的等步长仿射接口。既有三切片 Xenium 整切片遮盖的真实邻域均值 RMSE 0.83874，对比中心 0.84083。交互乘积 0.84480；切片与病理背景绑定。固定邻域算子与门的同时符号翻转可完全保留端点输出。 [作用转移](../../../src/world/transition.py#L323) · [扰动空间监督](../../../src/world/objectives.py#L127) · Xenium 对照（本地 `research/v4/r3_remote_20261201/README.md`） · 符号等价（本地 `research/mechanism_validation/REPORT.md`） |
| 残差 Flow | **C。** Flow 以源与条件记忆生成终点残差，积分步描述生成插值。中心化固定有限集合的潜均值，并使同批点相关。Parse 上同预测中心的 Flow Energy 为 0.42606，RNA 均值位移加经验残差为 0.02011。生成分支的形状收益和整条链路的预测表现应分别报告。 [Flow](../../src/world/generative.py#L43) · Parse（本地 `research/phase4_r2/REPORT.md`） · 采样评分口径（本地 `research/module_information_flow/REPORT.md`） |
| 表达解码与训练冻结 | **C。** `fit_endpoint` 冻结 RNA 编码器和解码器，继续训练动作和群体条件路径、转移及 Flow。冻结解码器能混合程序与残差，输出尺度为标准化表达。Parse 实测目标逐细胞编码再解码的诊断 RMSE 0.42796，与复杂预测器的 0.42755 类似，超过同数据的 RNA 平均位移 0.08927。保留同读出对照以测量状态、转移和解码各自的边际贡献。 [冻结](../../../src/world/model.py#L133) · [终点训练](../../../src/world/training.py#L288) · 目标回放（本地 `research/phase4_r2/REPORT.md`） |

同一项目的边界检查进一步区分已知阶段和时间窗外推。R8 的 Cuomo 已知阶段源参考 KRR 0.24493，严格未来的标量 0.33652、持久性 0.34479。去除与 Cuomo 重叠供体后的 Jerber 严格时间留出缺少实用增益。Waddington-OT 不同时间窗中，时钟和真实 RNA 的排序随预测跨度变化，同阶段换源可改善部分预测。在新的 Day 7 起步试验中，两步终点开环胜直接跨度模型，但两个系列的一步预测均落后于持久性。合成的动作支持证明和 A549 连续暴露比较也各有自己的试验边界。 R8（本地 `research/2026-12-01-supported-decisions/future/REPORT.md`） · 真实两步时序（本地 `research/multistep-intervention/early-multistep-experiments/natural/REPORT.md`） · 持续暴露独立复核（本地 `research/2026-12-01-frozen-interactions/future/exposure-verification.md`）

从本目录运行 `python -B audit_history.py` 可生成数值回执。另一个工作区的原始 TAR 可通过 `--archive` 指定。
