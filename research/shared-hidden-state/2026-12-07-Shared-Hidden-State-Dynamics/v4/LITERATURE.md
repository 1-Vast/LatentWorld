# LW-STATE-006 原始文献与方法比较

核验日期为 2026-12-07。WAVE 的基础项、响应项与可观测量约束为研究假设提供了直接来源。NextLat 已实现后续读出误差驱动的隐态学习。MERLIN 与 KoopCell 已实现带记忆的 Koopman 闭合，KoopCell 还直接使用未配对的单细胞群体快照。LW-STATE-006 尚需验证的具体问题是，在同期对照与真实时间边严格分工时，固定的响应读出能否让预测中态同时保留独立可读性、时间转移充分性与跨来源复用性。[WAVE 代码核对](WAVE_CODE_AUDIT.md) · [NextLat §3](https://arxiv.org/html/2511.05963v7#S3) · [MERLIN §3–4](https://proceedings.mlr.press/v306/lu26u.html) · [KoopCell §3](https://arxiv.org/html/2609.33350v1)

## WAVE 的三个结构结论

1. **加法条件模型。** WAVE 通过 $\hat y=B(z)+R(h,d)$ 将对照重建与条件响应相加。端点损失、验证差分和 KL 允许两个末层偏置作大小相等、符号相反的平移。基础支路和响应支路由此存在等价分解。同期对照匹配的监督对象是相对参照的端点响应。独立参照观测可用于分开衡量参照估计误差与响应误差。[论文 Eq. 2–8](https://www.nature.com/articles/s41467-026-77645-3) · [固定代码](https://github.com/ZJUFanLab/WAVE/blob/e27e453beb48d0ff912585060b5a09cb04335262/wave/train.py#L25-L60)
2. **β-VAE 的实际瓶颈。** 与主文 Methods 的维数描述有差异，补充表和作者代码显示 $h$ 为 256 维、$z$ 为 128 维，Fusion 读取 $h\oplus d$。KL 约束 $z$ 的分布，Fusion 仍可使用 $h$ 的信息。测试采样 $z$、后验均值及确定性瓶颈时，分别记录后续读出、端点预测与采样方差，方可解释信息保留差异。[补充表第 6 页](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-77645-3/MediaObjects/41467_2026_77645_MOESM1_ESM.pdf#page=6) · [固定代码](https://github.com/ZJUFanLab/WAVE/blob/e27e453beb48d0ff912585060b5a09cb04335262/wave/model.py#L5-L100)
3. **条件融合预测表达空间。** `GeneDrugFusion` 输出与表达同维的增量。LINCS 的参照按细胞系平均，sci-Plex3 的参照从同系独立对照细胞中抽样。WAVE 是 D1 参照条件预测的直接先例。原生 `ProgramAnchoredTransition` 已有状态与条件交互、配对参照抵消和单独漂移支路。以固定读出检验中态、基于真实观测约束闭合和对持续调用的状态语义做验证，才构成独立的实验问题。[WAVE 数据处理](https://www.nature.com/articles/s41467-026-77645-3) · [原生转移实现](../../../src/world/transition.py#L139)

## 五篇重点原文

### Olaf-World · 响应方向可作为坐标参照

Jiang 等，ICML 2026，PMLR 306。§3.1–3.2、Fig. 3 和 Appendix A 涵盖原任务及条件不可识别性。输入为真实相邻视频帧，潜在变化变量由看过当前及后续帧的逆模型推断。像素预测及 KL 形成第一项监督，冻结视频编码器的帧特征均值差提供跨片段方向参照。原文式 2 的帧差会望远镜求和为 $(s_K-s_0)/K$。作者将潜在变化序列平均后投影，用余弦对齐该参照。第二阶段以冻结的逆模型产生训练条件，并训练视频扩散模型。目标环境若有显式控制，则在实际观测中学习显式控制到该潜在坐标的映射。[正式论文 §3 与附录](https://proceedings.mlr.press/v306/jiang26m.html) · [固定 SeqΔ-REPA 实现](https://github.com/showlab/Olaf-World/blob/726fd284eff71e777e610109d568877b9a6d2344/lam/model_align.py#L109-L164)

输入外观可在后验路径泄漏给解码器。同向或相消的片段也给出明确反例。仅用均值方向可保留净变化，同时失去尺度、顺序及片段内来回变化。D1 能提供固定观察坐标中的群体参照差，D2 才提供有物理含义的相邻群体帧。原生状态×条件门控之外，可独立检验统一响应坐标的作用。最小控制是在合成序列中保留边界差，分别改变上下文与段内顺序，比较有无冻结响应参照时的迁移与路径读出。近邻替代是原文中无 SeqΔ-REPA 的 β-VAE 潜在变化模型，或仅用稳定观测坐标的固定差分模型。[Olaf-World 原文 Fig. 3 与 Appendix A](https://proceedings.mlr.press/v306/jiang26m.html) · [外源状态反例](https://neurips.cc/virtual/2026/poster/153410)

### NextLat · 预测状态与冻结后续读出

Teoh 等。arXiv 首版为 2025-11-08，v7 为 2026-11-25，列入 NeurIPS 2026 官方程序。§2–3.2 的原始监督来自连续 token。Transformer 给出历史表示 $h_t$，递归模块根据 $h_t$ 和观察到的下一个 token 更新。主 next-token loss 保留，辅助目标包含下一隐态拟合和通过词表投影得到的后续预测分布 KL。固定提交中隐态目标停止梯度，Smooth L1 是实际隐态损失，KL 中教师 logits 与读出头权重停止梯度。辅助预测路径仍能将梯度传给预测模块及训练时的 trunk。正式语言模型推理保留 Transformer 的常规推理路径，并提供可选的 speculative decoding。[原文 v7](https://arxiv.org/html/2511.05963v7#S3.SS2) · [NeurIPS 程序](https://neurips.cc/virtual/2026/poster/155772) · [固定实现](https://github.com/JaydenTeoh/NextLat/blob/3770be6009cea2b3c455a9ce7f2ca88b504bb955/models/model_nextlat.py#L291-L329)

预测状态所需的前提包括后续分布的充分区分，以及更新与条件预测的一致性。只监督下一步可能合并下一步分布相同、远期分布不同的历史。词元序列提供密集的真实次序，实测 RNA 中态只有在存在合法观测时才可作教师或更新输入。原生 LatentWorld 已经暴露 `initial_state()` 与 `step()`。候选的不同之处是独立冻结的语义检查由预测状态本身通过。最小区分实验可在合成部分可观测序列中固定训练读出 A，比较破坏 A 所依赖方向前后的预测中态，再由独立读出 B 区分远期结果。需保留相同坐标和参数预算的普通隐态拟合作为对照。既有 FRALT 审计已覆盖固定线性读出的度量等价，相关损失与理论最小对照沿用该审计。[NextLat §2–3](https://arxiv.org/html/2511.05963v7) · [LW-STATE-005 先例](../v3/LITERATURE.md) · [原生状态接口](../../../src/world/model.py#L66)

### MERLIN · 有限维闭合与记忆残差

Lu 等，ICML 2026，PMLR 306。§2.2、§3.2–3.3、§4.1–4.2 与 Appendix A 给出不规则空间网格上的 PDE 轨迹任务。理论假设自治、适定演化，有限观测子空间的投影可产生显式记忆积分及正交动力学项。训练阶段一以定间隔测得的连续帧拟合延迟编码的隐态、可解码观测及有限维仿射推进。阶段二冻结 encoder 和线性骨干，学习由历史推动的泄漏记忆或有限窗 LSTM 修正，并以隐态误差、观测误差及修正项范数训练。推理从数帧历史起步，再递推骨干与记忆。[正式论文 §2–4](https://proceedings.mlr.press/v306/lu26u.html) · [固定记忆实现](https://github.com/RobinLufdu/MERLIN/blob/867ef5633704aa8c3a0f7d9ec5504df5a27d568f/MERLIN/latent_discrete.py)

两个来源若有相同当前表征、不同历史及不同未来，则当前坐标不充分。增加当前状态可观测量和增加因果历史都可能解除歧义。原生 `step()` 传播当前 latent 节点与背景；这里增量体现为对截断状态的独立记忆检验。D0/D1 缺少该检验所需的时间标签，D2/D3 只有同一物理身份和合法历史才可充当对照。最小实验在延迟合成系统中比较同预算的扩大当前观测、真实历史、组内置换历史和无历史，检验多步末端及独立读出。如果置换也改善，额外参数或背景代理即可解释收益。最接近替代是相同编码坐标上的仿射 Ridge 或已能由当前输入初始化的 Markov 增广状态。[原文定理与 §4.2](https://proceedings.mlr.press/v306/lu26u.html) · [原生接口](../../../src/world/model.py#L82)

### KoopCell · 未配对快照上的 Koopman 推进

Lu、Zhang、Zhou 等。arXiv `2609.33350v1`，2026-09-27，预印本 DOI `10.48550/arXiv.2609.33350`。读 §3.1–3.2、Theorem 3.1、§4 与附录 A.1–A.4。模型将表达和采样时间编码进 VAE，交替估计分布生成元与更新编码。固定坐标时通过弱连续方程匹配分布的时间演化。有限测试函数将其化为加权最小二乘，唯一解需要测试 Gram 正定且设计满列秩。弱残差收敛、分布预测和强算子收敛需要不同额外条件，后两者涉及有限时间稳定性及分布对线性传播的确定性。KoopCell-M 将未知记忆显式放入扩展 Markov 状态，使用路径类别的混合初始化，观察初值与路径组分共同参与推进。[原文 §3、Theorem 3.1 与 Appendix A](https://arxiv.org/html/2609.33350v1) · [版本与预印本 DOI](https://arxiv.org/abs/2609.33350v1)

即使匹配全部边缘分布，族的对称性仍可使不同线性算子在统计上无法区分。例如各向同性静态分布对任意旋转都相容。D2 快照可提供分布方程所需的真实时间标签，单一背景、少量时间或重叠身份可能留下严重的设计秩缺口。检验候选时应报告弱设计的有效秩、所支持的作用范围及留出分布误差，再用具有不同轴向初始分布的抽象系统做可证伪试验。原生 `step()` 的复用接口之外，KoopCell 已覆盖从群体快照估计 Koopman 传播和记忆的关键方法。近邻替代是固定观测坐标上的仿射群体推进与无推进器的时间边缘模型。可归于 CLOB 的剩余命题是观测锚定与有限样本条件下的可审计闭合。该命题需要额外的支持诊断和独立评估。[原文 §3.1、Appendix A.4](https://arxiv.org/html/2609.33350v1) · [LGP-OT §4](https://proceedings.mlr.press/v306/balik26a.html)

### LGP-OT · 破坏性观测的时间边缘基线

Balık 等，ICML 2026，PMLR 306。§4.1–4.5 与 §5 使用多时点的独立 scRNA-seq 群体样本，拟合随时间变化的潜在均值和异方差。Hilbert 空间近似使高斯过程可低秩表示。每个时间先从潜在边缘分布采样，经 decoder 推送到表达空间。式 7 对表达空间的熵正则 Wasserstein 匹配取变分期望，并加上全局时间函数的 KL 惩罚。主模型是 decoder-only。从任意观测恢复个体坐标需另行反演。推理可以直接按时间查询群体边缘分布。[正式论文 §4 与 Eq. 7](https://proceedings.mlr.press/v306/balik26a.html) · [固定分布损失实现](https://github.com/YigitBalik/LGP-OT/blob/287c56103e01099216d465d6e67b6063171b7e22/optim/loss_func.py)

同一组时间边缘有多种跨时间耦合。平滑时间先验支持时间插值，边缘分布损失只能检验分布对齐。D2 的群体快照已经覆盖该观测结构。群体动力学候选的最低对照可以是用相同评分和时间信息访问的直接边缘预测。以合成纵向群体改变起始分布、保持时点标签，然后检验模型的预测是否随合法起点改变。如果直接时间模型在留出分布上表现相当，则需独立证据支持起点状态的新增价值。最接近替代为同数据构造的固定坐标时间回归及无动作 KoopCell 传播。[原文 §4.2、§5](https://proceedings.mlr.press/v306/balik26a.html) · [KoopCell 方法](https://arxiv.org/html/2609.33350v1)

## 版本、代码与材料就绪性

| 工作 | 版本与阅读位置 | 官方代码及材料 | 本项目对照资格 |
|---|---|---|---|
| WAVE | *Nature Communications* 17, 10995，出版全文、Methods、补充表 | `e27e453beb48d0ff912585060b5a09cb04335262`，MIT。Figshare v3 元数据可见，归档权重对应版本待核验。 | D1 结构先例。精确复现依赖矩阵预处理及权重版本。 [期刊](https://www.nature.com/articles/s41467-026-77645-3) · [代码](https://github.com/ZJUFanLab/WAVE/tree/e27e453beb48d0ff912585060b5a09cb04335262) |
| Olaf-World | ICML 2026 PMLR 306，正式 PDF §3、§4.5、Appendix A，SHA-256 前缀 `3df4a140df1e0a02` | `726fd284eff71e777e610109d568877b9a6d2344`，MIT，读 alignment 模块、README 与树结构。 | GO（结构比较）。配对视频监督与本项目时间数据粒度有差别。 [论文](https://proceedings.mlr.press/v306/jiang26m.html) · [代码](https://github.com/showlab/Olaf-World/tree/726fd284eff71e777e610109d568877b9a6d2344) |
| NextLat | arXiv v7 §2–3.2，NeurIPS 官方程序 | `3770be6009cea2b3c455a9ce7f2ca88b504bb955`，MIT，核对辅助损失函数及主要回传路径。 | GO（结构比较）。保持读出训练与测试职责分开。 [v7](https://arxiv.org/abs/2511.05963v7) · [代码](https://github.com/JaydenTeoh/NextLat/tree/3770be6009cea2b3c455a9ce7f2ca88b504bb955) |
| MERLIN | ICML 2026 PMLR 306，§2–4、Appendix A，SHA-256 前缀 `9918ea9da373042d` | `867ef5633704aa8c3a0f7d9ec5504df5a27d568f`，MIT，核对记忆模块及入口 `run_merlin.py`。 | GO（结构比较）。其原论文监督是同源连续 PDE 帧。 [论文](https://proceedings.mlr.press/v306/lu26u.html) · [代码](https://github.com/RobinLufdu/MERLIN/tree/867ef5633704aa8c3a0f7d9ec5504df5a27d568f) |
| KoopCell | arXiv v1 §3、§4、Appendix A，SHA-256 前缀 `8e1acb37bd784d0d`。本轮查明预印本身份。 | 论文未提供已核实的作者库链接。候选仓库路径返回 404。正式发表状态和配套代码仍待确认。 | GO（原文先例）；精确实现 RISK。优先保留快照对齐、设计算子秩和可识别边界。 [原文](https://arxiv.org/abs/2609.33350v1) |
| LGP-OT | ICML 2026 PMLR 306，§4–5，SHA-256 前缀 `99fff827785c37da` | `287c56103e01099216d465d6e67b6063171b7e22`，MIT。核对 `scripts/LGPOT.py` 的仓库入口与分布损失源码。 | GO（时间边缘基线）。真实数据复现需要另核共同输入、基准拆分与评分实现。 [论文](https://proceedings.mlr.press/v306/balik26a.html) · [代码](https://github.com/YigitBalik/LGP-OT/tree/287c56103e01099216d465d6e67b6063171b7e22) |

“GO（结构比较）”指题录、原文机制与调用条件可用，作者结果的独立运行及本项目数据复现属于另一项证据。上述 PMLR 论文以卷页和出版方 PDF 定位，来源页面未列独立 DOI。Git 提交记录的是 2026-12-07 实际检查的版本，论文各项实验所用训练提交仍由原始作者记录决定。

## 其余线索与核查记录

- **Learning to Perceive the World Through Control**（Bastankhah 等）已成为 ICML 2026 PMLR 306 正式论文。§4–5 将控制相关表示放入 MDP 和技能条件框架，噪声不变性与多步预测误差依赖理论中的环境和控制覆盖。该工作用于记录表示充分性所需的条件。作者站点与原文已核到，单独实现版本待确认。[正式论文](https://proceedings.mlr.press/v306/bastankhah26a.html) · [作者站点](https://mahsa-bastankhah.github.io/MISL/)
- **LatentTSF**（Yang 等）为 ICML 2026 PMLR 306 正式论文。读 §3.2–3.5，分两阶段建立后续可预测的隐态并做多步预测，依赖已排序的时间序列。作者站点与公开代码入口已核到，本轮保留为后续读出对照。[正式论文](https://proceedings.mlr.press/v306/yang26y.html) · [作者代码](https://github.com/Muyiiiii/LatentTSF)
- **DDP-WM**（Yin 等）为 ICML 2026 PMLR 306 正式论文。读 §3.2–3.3，使用真实视频与空间掩码将主要交互与背景动力学分配到不同预测子系统。它提示对照应区分物理背景与状态信息。官方项目页提供实现入口，版本未固定。[正式论文](https://proceedings.mlr.press/v306/yin26l.html) · [作者代码](https://github.com/HCPLab-SYSU/DDP-WM)
- **Why Latent Actions Fail, and How to Prevent It**（Lee 等）列入 NeurIPS 2026 官方程序，原始预印本为 `2605.20223`。线性模型分析说明未来观测的外源状态可进入由重建学习的变化变量，适合作为 Olaf-World 的反例来源。核对范围为官方程序及作者摘要，配套代码待核。[NeurIPS 程序](https://neurips.cc/virtual/2026/poster/153410) · [作者预印本](https://arxiv.org/abs/2605.20223v2)
- **Semigroup-JEPA** 与 **When Does LeJEPA Learn a World Model?** 提供时间一致性及可识别性先例。前者当前证据为 2026 年预印本。后者在特定平稳高斯过程、转移与编码假设下讨论可识别性的结论。对应于本项目的前提是实际观测时长与身份支持，并由留出轨迹误差与组合误差共同核对。[Semigroup-JEPA](https://arxiv.org/abs/2609.10464) · [LeJEPA 理论原文](https://arxiv.org/html/2605.26379v1) · [NeurIPS 程序](https://neurips.cc/virtual/2026/poster/152207)

先按附件中的题名与 DOI 查询出版方、PMLR、NeurIPS、arXiv 及作者仓库，后续按 `Koopman single-cell dynamics distribution snapshots`、`Non-Markovian closure branching population snapshots`、`next latent prediction frozen output head`、`SeqDelta REPA action semantic alignment` 和 `latent Gaussian process optimal transport temporal RNA` 补查。最重要的增量是 WAVE 补充表的维数说明、KoopCell 正文与定理前提，以及两篇原作为无推进器和有推进器基线的区别。复用 v3 的 PSID 和 VaGraM 冻结证据，避免重复全领域收集。核验范围为出版 PDF、开源预印本、官方元数据与静态代码。对审稿平台的 KoopCell 候选请求返回 403，文献身份和方法采用 arXiv 正文核验。本轮没有执行外部代码、下载模型权重或生成实验分数。[v3 已核先例](../v3/LITERATURE.md)

