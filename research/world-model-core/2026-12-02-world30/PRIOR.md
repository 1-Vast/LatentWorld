# 30 轮训练前定向先例与方法审计

日期：2026-12-02。目标：判断共同响应之外的群体特异修正、预测中态和多步转移是否值得保留。输入为只读复用的 [LITERATURE.md](../../midpoint-state/2026-12-02-response-memory/LITERATURE.md) 与 [REPORT.md](../../midpoint-state/2026-12-02-response-memory/REPORT.md)。本次为 detailed / baseline / targeted 的增量核验，未运行训练、下载数据或修改服务器；未建立平行资料库。执行者继承父任务运行配置，未声称切换到技能默认模型。

## 训练前可直接采用的判决

**继续测试，但把“训练共同响应 + 可收缩个体修正”设为必须击败的基线；不要把 30 轮调参本身当成独立复制。** 上轮 44 个终点克隆中 30 个起点只测一细胞，且自身预测第一步与错换几乎一致。终点有可重复差异并不保证部署可见起点能解释差异。对应实验应允许个体修正退回零，而不能强迫每个克隆拥有不同响应。

**开环、实测中态重启和滤波必须分开命名。** 预测 D4 后继续推进不获得真实 D4；真实 D4 重启是增加测量的信息条件。中态监督可使用训练克隆的未来，但测试时不能注入测试未来或用其选择收缩程度。

**保留原尺度误差主指标，补预先固定的特异性与正控制。** 后补一个好看的指标不能撤销原验收失败。可同时报告留出群体的配对 MSE/RMSE、自己相对同协议错换的改变量，以及重复半份终点作为诊断正控制。正控制使用测试结局，只属于诊断，不是可部署基线。

## 4 篇新增直接相关一手来源

以下是方法先例/反证，非作者模型的精确复现候选。四项材料 GO/RISK/DROP、训练资源适配及 published-score comparison 在此不适用；作者运行均未复现，不借用其数值作为本项目分数。

| ID / source | 实际阅读范围与原始证据 | 对本任务的判决及边界 |
|---|---|---|
| P1 Ahlmann-Eltze, Huber & Anders, **Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines**, Nature Methods 22, 1657–1661 (2025), DOI 10.1038/s41592-025-02772-6 | P：官方出版社检索返回正文有关 Fig.2、线性/加性模型段落；PMC 返回首屏但后续验证码，出版社直接 open 失败，因此不标全文读完。[出版社](https://www.nature.com/articles/s41592-025-02772-6)；[PubMed](https://pubmed.ncbi.nlm.nih.gov/40759747/) | 支持保留均值、线性与适用时的加性强基线。它比较留出扰动，不能直接证明留出克隆的个体效应不可预测。不要用“深度模型普遍无效”扩大结论。 |
| P2 Miller et al., **Deep learning perturbation models can outperform baselines on calibrated metrics**, Nature Biotechnology, published 2026-10-01, DOI 10.1038/s41587-026-03307-w | P：官方站点搜索返回 Main、Methods/Baseline definition、Metric calibration、Retrieval、限制及扩展图 6–8；直接 open 失败。检索返回的完整相关章节可读，非全篇及全部补充。[正式版](https://www.nature.com/articles/s41587-026-03307-w) | 其正控制与均值对照提示指标可能掩盖特异信号；作者明确保留直接误差作现实性护栏。对本项目：补同协议响应检索和重复半份正控制；原误差差不能因此免验。作者未覆盖 unseen-context 任务，故不把其结果外推为克隆个体化已成立。 |
| P3 Dimmery, Bakshy & Sekhon, **Shrinkage Estimators in Online Experiments**, arXiv:1904.12918v1, 2019-04-29 | P：实际读取 HTML §1–3、式(1)–(3)，包括共同均值、组间离散和均值估计不确定性，以及极端组的失败风险。[固定 v1](https://arxiv.org/html/1904.12918) | 支持以共同响应为中心进行部分汇聚，并记录共同中心本身的不确定性。原任务每组已有响应均值；本任务留出克隆仅见起点，不能照搬其公式估计测试响应。建议仅在训练/内验证估计修正幅度，测试不再拟合。 |
| P4 Sun, Venkatraman, Boots & Bagnell, **Learning to Filter with Predictive State Inference Machines**, ICML 2016, PMLR 48:1197–1205 | P：官方 PDF pp.1–5，§2–4.2，式(3)、Algorithm 1；核到 §3 的 uncontrolled discrete-time time-invariant 与 k-observable 假设。[会议页](https://proceedings.mlr.press/v48/sun16.html)；[原文 PDF](https://proceedings.mlr.press/v48/sun16.pdf) | 支持“状态用未来可观测量的预测来约束”是已有方法思想，并支持用自身滚动产生的状态训练后继。但其更新使用最新实测观测、目标是 closed-loop filtering，不能当作稀疏 RNA 开环药物递推的保证；多跨度监督也不证明中态具有个体化价值。 |

## 分组单位与信息公平：冻结建议

1. **独立单位由采样设计决定。** LARRY 同一条形码的所有细胞、两臂和各日必须同折，评分与重抽以克隆为单位；供体数据以供体为单位，培养实验以培养重复为单位。密集活细胞轨迹先按实验重复分折，同细胞的重叠窗口不能跨折。多个窗口不是新增独立细胞，多篇论文使用同数据也不是复制。
2. **训练共同中心逐外折重算。** 按独立群体等权平均响应，另报细胞数加权敏感性；两者回答不同的目标群体。基因选择、PCA、标准化、时钟、残差尺度和收缩系数仅拟合训练部分，候选选择限内层开发。所有外折测试结局在 30 轮锁定后统一打开。
3. **直达给予同样可见信息和训练标签。** 若递推获得 D4 与 D6 辅助监督，直达也应允许等预算多目标监督；若阶段后验或细胞数进入状态，强直达应得到同样输入。记录 30 轮中每个候选实际改动、种子、训练次数、接受规则与搜索预算；额外救援不悄然增加某一路的候选数。
4. **自身/错换保持协议与信息量。** 在同外折、相同动作日程/可见阶段内作无固定点置换；近似细胞数或相同可估统计量可作预设敏感性。保留自身起点，仅交换首段新增量，和交换整个中态是两个不同干预。只有一个可交换单位时记不可计算，不跨协议补人。
5. **实测 D4 重启使用共同可测子集与共同读出。** 先做预测/实测 D4 × 在预测/实测 D4 上训练的读出交叉表，区分输入域偏移；各读出使用同一训练折。原生隐态绕过解码/重编码时单列，不能混成中态信息收益。
6. **均值、零修正、直达均须保留。** 建议预测写成训练共同响应加 λ×个体残差，λ=0 是候选。λ 不由外测表现回填。单细胞起点无法估计群体内方差，不能把补零方差当作真同质性。按起点细胞数和终点覆盖分层报告，但小子集结论限于该覆盖范围。

## 30 轮计划的可实证验收

| 问题 | 支持它的最小证据 | 推翻/限制它的结果 |
|---|---|---|
| 起点可恢复个体响应吗？ | 外测个体修正优于训练共同响应，且自身优于同协议错换；逐独立单位配对报告 | 只有 λ→0 获益，或自身与错换相同：支持收缩/共同响应，未支持个体化 |
| 中态是否承载后续有用变化？ | 保持起点，去除/错换预测新增量会稳定变差；同信息强直达仍是对照 | 仅完整中态交换有效，新增量交换无效：可能只携带稳定身份或旁路 |
| 多步递推是否必要？ | 同预算、同输入标签的直达对照外测受益；两步各自有配对优势 | 中态监督改善整体误差而直达相同/更好：可支持表示学习，不能支持递推必要 |
| 指标能看见真差异吗？ | 互不重叠的响应半份优于错配，预设检索对真配对敏感 | 正控制也无法区分：该子集/指标证据不足；不自动判模型有用 |
| 跨系统可迁移吗？ | 各系统独立单位上同方向结果，分系统单位制报告 | 单个系统成功或绝对误差跨系统混排，不支持普遍迁移 |

若有锁定后的预测，残差 p 与同一训练中心化的真实响应 r 的 MSE 增益可报告为 mean(2rp−p²)，其与原 MSE 比较完全等价；对重复半份 a,b，可报告 mean((a+b)p−p²)。两侧同时减同一均值不能改变平方误差，因此仅“中心化再评分”不是新性能。该恒等式是本审计的代数推导，非上述论文实证结论。

不把所有基因视作独立样本，不把外折当作 5 个独立研究。区间至少按独立生物单位配对重抽；若仅重抽固定预测，要标明未包含训练重拟合不确定性。两个实验重复的方向一致可描述，不能靠大量窗口制造很窄的总体推断。30 轮模型选择的误差应靠未打开外测控制，外测反复反馈后的最佳轮次仅能称探索。

## 检索与停止记录

全部检索于 2026-12-02，经内置 web.run，未使用 OpenAlex 额度。第一组查询：`single cell perturbation prediction simple mean baseline linear models benchmark 2025 Ahlmann Eltze`、`Predicting cellular responses to complex perturbations linear single cell GEARS benchmark mean 2024`、`empirical Bayes heterogeneous treatment effects shrinkage individual response paper`。第二组：`multi step prediction state space models instrumental variables predictive state representations Boots Siddiqi Gordon 2011 learning dynamical systems`。第三组用 P1/P2/P4 全标题及 `Supervised Learning for Dynamical System Learning` 定位官方版本。后者仅作线索，未纳入四篇正式判决。

计 3 次 query 批次、4 次 open 批次（合计 5 次 web 工具调用，部分调用同时含 query 与 open），定向三轮已覆盖强均值反证、校准反驳、收缩假设及预测状态边界，停止扩展。PMC 的验证码及出版社 direct-open 故障均隔离，未绕过；P1/P2 以官方搜索实际返回章节记录为 P 级，不冒称全文读完。未核全部补充、作者代码、固定划分与训练资源，所以本报告不是精确论文分数复现的准入证明。
