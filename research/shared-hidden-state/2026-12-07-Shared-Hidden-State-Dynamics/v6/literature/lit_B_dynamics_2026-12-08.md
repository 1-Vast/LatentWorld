# 动作条件世界模型 / 多步推演稳定性 / 观测修正 —— 2025–2026 检索笔记（2026-12-08）

任务：为"缺少真实动作分支点"的群体级 scRNA 世界模型（460 条相邻窗边、158 窗口 = 82 训 / 76 留出、2,048 基因；sci-Plex3 每板单时间点）找可执行的检验方法。

**来源状态先说明**：与本题最贴的 2025–2026 工作多数是 arXiv 预印本；确认到会议/期刊的只有 Align-DA（NeurIPS 2025）、Systema（Nat Biotechnol 2025）、指标校准（Nat Biotechnol 2026）。没有检索到任何一篇直接解决"没有真实分支数据如何检验动作条件"的论文——下面每条的迁移测试都是我的构造（标注为推断），阈值也是我设的。

---

## 1. Counterfactual Action Evaluation, Observation Bottlenecks, and Representation Geometry in Joint-Embedding Predictive World Models
arXiv:2610.02860（2026-10，预印本，录用状态未确认）<https://arxiv.org/html/2610.02860>

- **解决什么**：低潜空间预测误差不能证明模型区分了动作后果；给出"动作是否真被用上"的可测量协议。
- **机制**：把同一次干预从 simulator state → raster observation → target embedding → predictor output 四级追踪；比较动作反事实响应与**范数匹配的状态扰动**响应。原文：换动作后 41.5% 的单步 raster 对完全相同；579 个高可见反事实对上动作响应中位 0.0051 / 0.0217（两个种子），而匹配的状态扰动给出 190× 与 53× 更大的 predictor 变化。
- **迁移测试（推断）**：在 158 个窗口里找"准分支"——起点状态距离 ≤ 窗口内重复噪声 SD、动作不同的边对（同板不同化合物/剂量），用其**真实终点差**作观测到的动作对比。量两个：(a) 模型在准分支上的预测对比与真实对比的相关；(b) 同一 S 上动作交换 vs 范数匹配状态扰动的预测变化比 R = D_act/D_state。失败：R < 1，或 (a) 的 bootstrap CI 含 0 → 动作条件不成立。
- **风险**：准分支对可能很少，起点距离受选择偏差影响。

## 2. Understanding Rollout Error in Graph World Models
arXiv:2606.27780（2026，预印本）<https://arxiv.org/html/2606.27780v2>

- **解决什么**：把"多步变差"变成可检验的量——单步误差一致有界并不阻止多步误差增长。
- **机制**：Theorem 6 给出 e_k ≤ L_F^k e_0 + ε_F (L_F^k−1)/(L_F−1)，误差由单步误差 ε_F 与转移的放大因子 L_F 共同决定；L_F<1 才有界。原文明确："even a uniformly bounded one-step transition error can increase across a multi-step imagined trajectory"。
- **迁移测试（推断）**：在 82 条训练边上估 ε̂（一步残差范数中位）与 L̂（对 T 在留出起点做 JVP 幂迭代取谱范数）；预测 e2_pred = L̂ε̂ + ε̂，与实测两步误差比。判读：L̂<1 且 e2 > 3·e2_pred 且一步误差未升高 → 两步变差**不是**累积误差，而是两步样本总体不同（查时间窗/剂量/板组成），不得写成"动力学不稳定"；L̂≥1 → 转移扩张，先加谱半径/信赖域约束。
- **风险**：2,048 维有限差分的 L̂ 噪声大，界是最坏情形，偏松。

## 3. State-Readout Decoupling for Latent World Models (SRD)
预印本／实验室技术报告（2026，状态未确认）<http://agentic-intelligence-lab.org/files/SRD.pdf>

- **解决什么**：递归 rollout 本身是误差源；直接预测整条 horizon 的隐状态轨迹比逐步递归稳。
- **机制**：GRU 在完整 action horizon 上推进隐藏状态序列，共享 readout 对每个隐藏状态做 horizon-aligned 监督，把"递归构造的潜预测链"换成 horizon 级轨迹。原文：LeWM/PLDM 四个任务八项中七项更好，参数少 53–58%、评测时间少 44%；长 horizon 压力测试中优势**变大**。
- **迁移测试（推断）**：同参数预算下比"递归 T∘T"与"直接两步头 H(S,a)"；量 r = err_direct/err_recursive 与误差随步长的斜率。失败：r ≥ 0.8 或两者斜率无差别 → 递归不是瓶颈，别再改架构。
- **风险**：直接两步头可能靠终点分布相关结构作弊，必须同时过 §1 与 §6 的对照。

## 4. A Health Trajectory Model with Language-Informed Data Assimilation
arXiv:2611.39583（2026-11，预印本）<https://arxiv.org/html/2611.39583v1>

- **解决什么**：拿到新观测后怎样更新隐状态——用预测残差更新，而不是用原始输入覆盖。
- **机制**：按连续-离散滤波写法 z ← z⁻ + K(m − O(z⁻))；原文："we update the latent state using the prediction residual of an incoming observation rather than overwriting it with raw inputs"。
- **迁移测试（推断）**：在 (S, 真实中点 M, 真实终点 E) 三元组上比三种修正：自由推演 / 覆盖式重编码 z←E(M) / 残差式 z←z⁻+K(m−O(z⁻))，K 在训练三元组上拟合。量 = 修正后两步误差降幅 Gain 与 K̂。失败：Gain 的配对 bootstrap CI 含 0，或 K̂→1（覆盖最优，滤波无必要）/ K̂→0（观测无信息）。必须配 placebo：M 换成范数匹配的错条件中点，Gain 必须消失。
- **风险**：K 可能吸收板/时间结构而非观测信息，placebo 是唯一守卫。

## 5. Align-DA: Align Score-based Atmospheric Data Assimilation with Multiple Preferences
NeurIPS 2025（poster）<https://arxiv.org/html/2505.22008v1>；会议版 <https://dl.acm.org/doi/10.52202/085713-2134>

- **解决什么**：观测相对高维状态稀疏时 DA 是病态的；把"观测+先验恢复全状态"写成生成过程。
- **机制**：用 mask m 区分已观测/未观测，把掩码观测与先验重建拼接后编码成分析态，再用偏好/奖励信号修正先验——未观测部分由先验填，而不是当零。
- **迁移测试（推断）**：把中点观测人为掩掉一部分基因（观测比 5/15/30/50%），比"覆盖式重编码"与"掩码+先验重建"的两步误差。失败：50% 观测比下掩码重建不比覆盖好（CI 含 0）→ 限制在**表征误差**（潜状态装不下观测），先修 encoder，不要调滤波。
- **风险**：原文是大气场，空间平滑先验在基因空间没有对应物。

## 6. Negative Control Falsification Tests for Instrumental Variable Designs
arXiv:2312.15624（2024，2025-04 修订；NBER SI 2024 有 slides）<https://ar5iv.labs.arxiv.org/html/2312.15624>

- **解决什么**：在混杂数据上，用"本该为零的关联"检验设计/模型是否在拟合混杂。
- **机制**：NCO = 与处理无关但共享混杂结构的结局，处理不应与之相关；NCI = 与结局无关的工具；两者都是条件独立检验。原文统计 5 个顶级经济期刊最被引论文中 51% 使用此类 falsification 检验。
- **迁移测试（推断）**：构造零效应动作：(a) DMSO→DMSO 边；(b) 同化合物同剂量跨板重复对（只差批次）。要求模型对它们的预测响应落在 placebo 零分布 95% 区间内，且按效应强度排序排最后。失败：任一 placebo 组的预测效应 CI 排除 0 → 动作通道在拟合批次，动作条件结论作废。
- **风险**：DMSO 孔与处理孔可能存在系统性差异，"零效应"本身带偏。

## 7. Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation
Nature Biotechnology 2025 <https://www.nature.com/articles/s41587-025-02777-8>

- **解决什么**：多数方法只学到"扰动 vs 对照的系统性差异"，标准指标因此高估性能；把评价移到 perturbation-specific 部分。
- **机制**：在 10 个数据集、3 种技术、5 个细胞系上量化 systematic variation（selection bias 或混杂造成的一致转录差异），构造强调 perturbation-specific 效应的指标，并要求预测重建整个扰动景观。原文：常见指标对这些偏差敏感，导致性能被高估；未见扰动的预测显著难于标准指标所示。
- **迁移测试（推断）**：把"共同参照"基线显式当作 systematic variation——每个留出条件的位移投影到共同成分，取残差作 specific 目标，模型增益必须在**残差**上仍显著（配对 CI 排除 0）。失败：去掉共同成分后优势消失 → 该模型只是在复现共同参照。
- **风险**：我们的共同成分与板/时间完全混淆（每板单时间点），specific 残差可能仍是批次。

## 8. Deep learning perturbation models can outperform baselines on calibrated metrics
Nature Biotechnology 2026 <https://www.nature.com/articles/s41587-026-03307-w>

- **解决什么**：模型打不过简单基线，可能是指标分不清"有信息"和"无信息"的预测。
- **机制**：给指标配正/负对照——负对照是均值基线（8,192 个随机对照细胞的平均谱），正对照是**插值重复**（真值与均值按 α 混合）；用 dynamic range fraction 量化指标可分辨范围；另有 technical-duplicate 上界。在 14 个数据集、18 个指标上发现 MSE、Pearson Δ 等常被"信号稀释"压扁。
- **迁移测试（推断）**：对 ED/MMD/相关类指标构造 μ(α)=(1−α)μ_mean+αμ_true，α∈{0,0.25,0.5,0.75,1}；要求分数随 α 单调且 DRF ≥ 0.2。失败：不单调或 DRF<0.2 的指标直接弃用，否则"模型不如基线"的判词可能只是指标造成的。
- **风险**：插值正对照奖励平滑插值，可能偏向线性模型；需同时报 technical-duplicate 上界。

---

## 最该先做的一条

§1 的准分支比值 R = D_act/D_state，配 §6 的 placebo。它不需要新数据、不需要训练，只在 76 条留出边上做推理，却把"动作是否被用上"变成一个可证伪的比值，并且直接替代缺失的真实分支点。若 R < 1，之后任何两步 rollout 或观测修正的增益都不能归因于动作条件，训练预算应当停在这里。前置条件：若读数是 ED/MMD，先用 §8 的插值正对照证明该指标单调（否则 R 本身也不可信）。
