# 历史版本与早期验证入口

本目录保存两套历史研究版本包与四项 v5 时代早期验证研究，均保留原目录名与冻结记录作为来源身份：`v4`、`v5` 两个历史版本研究包；`phase4_r2`、`module_information_flow`、`mechanism_validation`、`remote_framework_validation` 四项 v5 时代早期验证研究。本页是这些包的入口说明，不按时间复述各包内容；现行按主题阅读请回到 [研究 README](../README.md) 的主题表，按日期检索见 [CATALOG](README.md#按日期索引历史实验) 的「历史版本与早期验证」一节，现行代码与版本以项目 [README](../../README.md) 和 [CHANGELOG](../../CHANGELOG.md) 为准。

## 目录内容

- **`v4/`**：v4 版本包（对应 R3 研究线），含 `r3_deep`（五轮深度研究交付）、`r3_followup`（独立复核与观察预测）、`r3_head_selection`（预测头选型）、`r3_iterations`（五轮机制学习）、`r3_remote_20261201`（远程增补验证）、`tabula_future`（Tabula Sapiens 预训练与未来状态）、`v6_five_rounds`（v6 五轮服务器研究），以及 R3 研究/源码 ZIP 与 docx 报告。
- **`v5/`**：v5 架构与研究报告时代的研究包，含 `2026-12-03-report10`（按 v5 研究报告完成的十轮实验）、`2026-12-03-tensor20`（欧氏张量几何 15 轮与规模化训练验证）、`causal_queries`、`conditional-population-flow`、`r6_iterations`、`r7_identified_rollout`（R6 时间外推与 R7 多步推演），以及 v5 研究报告 PDF 与整合 docx。
- **四项早期验证**：`phase4_r2` 保留 Phase IV-R2 的阶段交付、统一比较与 `SHA256SUMS`；`module_information_flow` 保留逐模块与信息流审查；`mechanism_validation` 保留可辨识性与跨环境验证；`remote_framework_validation` 保留 v5 服务器远程验证的协议与证据清单。

## 包目录与研究内容

研究内容按各包主 `REPORT.md` 的标题与导语各压成一句；「现行入口」给出本目录内的阅读起点，主题层面的衔接见下节。

| 包目录 | 研究内容 | 现行入口 |
|---|---|---|
| `v4/` | 以[五轮深度研究交付](v4/r3_deep/REPORT.md)为主报告（导语：「以直接跨跨度的 RNA 读出承担未来群体均值预测。隐空间用于一步预测的候选辅助通路。」），同包另有预测头选型、R3 五轮机制学习、独立复核与观察预测、远程增补、Tabula 预训练及 v6 五轮研究。 | [v4/r3_deep/REPORT.md](v4/r3_deep/REPORT.md)（其余子包各取目录内 `REPORT.md`／`README.md`） |
| `v5/` | 以[按 v5 研究报告完成的十轮实验](v5/2026-12-03-report10/REPORT.md)为主报告：「完整 RNA 动态修复了原模型的一处具体限制，但预测中态仍未通过跨来源和后续动作的验收」，并收欧氏张量几何 15 轮、条件群体流、R6 与 R7 多步推演等记录。 | [v5/2026-12-03-report10/REPORT.md](v5/2026-12-03-report10/REPORT.md) · [v5/2026-12-03-tensor20/REPORT.md](v5/2026-12-03-tensor20/REPORT.md) |
| `phase4_r2/` | [LatentCellWorld v5 Phase IV-R2](phase4_r2/REPORT.md)：远程 Linux 回归 81 项通过，项目自训的冻结表示在四种留出方案上均落后 RNA+KRR，H1/H2 通过条件未满足、按协议暂停模型扩容。 | [phase4_r2/REPORT.md](phase4_r2/REPORT.md) · [复现说明](phase4_r2/README.md) |
| `module_information_flow/` | [LatentCellWorld v5 逐模块研究与信息流改进](module_information_flow/REPORT.md)：优先修正生成分布边际评分与静态缺列两类会改变结论的评价契约。 | [module_information_flow/REPORT.md](module_information_flow/REPORT.md) · [协议](module_information_flow/protocol.md) |
| `mechanism_validation/` | [LatentCellWorld 交互机制的可辨识性与跨环境验证](mechanism_validation/REPORT.md)：检验隐状态是否提供 RNA 之外的独立预测增益，并给出跨环境可估性、符号歧义与空间聚合反例。 | [mechanism_validation/REPORT.md](mechanism_validation/REPORT.md) · [复算回执](mechanism_validation/v5_check_results.json) |
| `remote_framework_validation/` | [LatentCellWorld v5 远程验证报告](remote_framework_validation/REPORT.md)：记录 v5 服务器部署故障处理、数据与元数据核查，以及本次两端 42 个指定文件 SHA-256 全部一致。 | [remote_framework_validation/REPORT.md](remote_framework_validation/REPORT.md) · [验证协议](remote_framework_validation/protocol.md) |

## 冻结记录与旧路径

这些包按「原目录名 + 冻结记录」保留来源身份：包内 `SHA256SUMS`、`*.sha256` 与 `receipt.json` 等清单锁定被列出文件的哈希，整理与迁移时不再改写，因此包里个别旧相对链接与旧目录写法按原字节保留。迁移工具对「被清单显式列出哈希的文件」跳过改写的记录见项目根 [remap-applied.json](../../.codex/organization-research/remap-applied.json) 的 `skipped_frozen` 字段；本次按主题归并的映射见 [topic_mapping.json](../../.codex/organization-research/topic_mapping.json)。本页整理时已逐项核对下列冻结文件与其清单一致：[phase4_r2/REPORT.md](phase4_r2/REPORT.md)、[phase4_r2/README.md](phase4_r2/README.md)、[phase4_r2/DATA_AUDIT.md](phase4_r2/DATA_AUDIT.md)、[v4/r3_deep/REPORT.md](v4/r3_deep/REPORT.md)、[v4/r3_deep/REPRODUCE.md](v4/r3_deep/REPRODUCE.md)、[v4/r3_iterations/REPORT.md](v4/r3_iterations/REPORT.md)、[v4/r3_iterations/REPRODUCE.md](v4/r3_iterations/REPRODUCE.md)。

报告里的服务器路径、版本号与旧代码引用是历史记录，不是现行代码说明。旧写法与现行位置的对应关系如下：

| 报告里的旧写法 | 现行位置 |
|---|---|
| `research/phase4_r2/…` | [historical-versions/phase4_r2](phase4_r2/REPORT.md) |
| `research/module_information_flow/…` | [historical-versions/module_information_flow](module_information_flow/REPORT.md) |
| `research/mechanism_validation/…` | [historical-versions/mechanism_validation](mechanism_validation/REPORT.md) |
| `research/remote_framework_validation/…` | [historical-versions/remote_framework_validation](remote_framework_validation/REPORT.md) |
| `research/v4/…` | [historical-versions/v4](v4/r3_deep/REPORT.md) |
| `research/v5/…` | [historical-versions/v5](v5/2026-12-03-report10/REPORT.md) |
| 以旧目录为基准的 `../../src/…` | `src/` 现在位于仓库根：如 [phase4_r2/REPORT.md](phase4_r2/REPORT.md) 里的 `../../src/world/…` 应按 `../../../src/world/…` 读取；[v5/2026-12-03-tensor20/core-review/REPORT.md](v5/2026-12-03-tensor20/core-review/REPORT.md) 里的 `../../../../src/…` 需再加一级，按 `../../../../../src/…` 读取 |
| R2 冻结副本内的相对链接 | [v4/r3_followup](v4/r3_followup/README.md) 收存的是哈希固定的 R2 历史副本，其相对路径按原 R2 目录语境读取；逐项现行定位见 [R2_LINK_MAP.md](phase4_r2/R2_LINK_MAP.md) |

## 与现行主题的关系

以下只列能在文件中读到的衔接（不推测未记录的延续）：

- `mechanism_validation` → **动作机制与可辨识性**：[action-mechanism 主题入口](../action-mechanism/README.md)明确写「可辨识性结论与 historical-versions/mechanism_validation 的 v5 早期验证相接」；符号翻转复算见[用尚未辨清的机制选择动作](../action-mechanism/2026-12-01-supported-decisions/REPORT.md)，最大熵/广义力/空间聚合反例见[Celcomen 机制研究](../action-mechanism/2026-12-01-celcomen-mechanism/REPORT.md)。
- `module_information_flow` → **动作机制**：[Celcomen 机制研究](../action-mechanism/2026-12-01-celcomen-mechanism/REPORT.md)以「本项目既有信息流审查」引用本包。
- `phase4_r2` → **数据身份与统一基线**：[冻结交互实验的空间部分](../action-mechanism/2026-12-01-frozen-interactions/spatial/REPORT.md)用本包 `DATA_AUDIT.md` 作既有数据身份核查；[mechanism_validation](mechanism_validation/REPORT.md) 用 [BASELINE_COMPARISON.csv](phase4_r2/BASELINE_COMPARISON.csv) 作统一比较；[v4/r3_iterations/REPRODUCE.md](v4/r3_iterations/REPRODUCE.md) 用 [phase4_r2/manifests/core_before.sha256](phase4_r2/manifests/core_before.sha256) 作 42 项核心基线。
- `v5/conditional-population-flow` → **群体状态动力学**：[population-dynamics 主题入口](../time-and-dynamics/README.md)把本包条件群体流列为「复用共享群体流实现」的入口；[shared-hidden-state/v6](../shared-hidden-state/v6/README.md)记录对 v5 条件群体流的独立复核并注明其现行位置。
- `v5/2026-12-03-report10` → **发布与独立验证**：[核心验证的成脂外测复核](../release-and-validation/2026-12-04-core-validation/evidence/existing-positive.md)把本包 `dynamics` 与 `external` 作为原对照与外部预测锁。
- `v5/2026-12-03-tensor20` → **现行研究材料**：[研究 README](../README.md)「ATAC 与辅助模态」行链接同核多组学实验；[DynaVelo 试点](../time-and-dynamics/2026-12-03-dynavelo-pilot/REPORT.md)用其四供体同核结果；[五阶段模态诊断](../midpoint-state/2026-12-04-five-phase/diagnosis/modalities/REPORT.md)用其原始切片与条码核验；[跨分支文献比较](../multistep-intervention/2026-12-03-cv-branch30/LITERATURE.md)引其交互层为先例。
- `v5/r6_iterations`、`v5/r7_identified_rollout` → **动作机制**：[用尚未辨清的机制选择动作](../action-mechanism/2026-12-01-supported-decisions/REPORT.md)说明与 R7 的关系；两包汇总见下节。
- `v4` → **现行实验沿用其冻结档案**：[暴露面板核对](../action-mechanism/2026-12-01-supported-decisions/review/exposure-check.md)逐值核对 `v4/r3_deep/round4/wells.npz`；[用尚未辨清的机制选择动作](../action-mechanism/2026-12-01-supported-decisions/REPORT.md)引用 `r3_deep/round4/PROTOCOL.md` 与 `r3_remote_20261201` 的等预算对照。
- `remote_framework_validation` → 在本目录内是[逐模块与信息流改进](module_information_flow/log/iterations.md)的起点（以「已经过远程验证的 v5」为起点）；现行主题文件中未检索到对它的直接引用（截至本页整理时），其现行用途是保留这次远程验证的来源身份与证据清单。

## 历史 R6 与 R7 结果

下表汇总 R6 的时间留出实验与 R7 的多步推演实验，对应当时的核心提交 `e7da90d`（完整哈希 `e7da90d3…` 见[当时的分支核验](../action-mechanism/2026-12-01-celcomen-mechanism/evidence/framework-audit.md)）。真实数据部分提供协议、聚合回执及输入指纹。合成复现命令在文末。

| 问题 | 实验结论 |
|---|---|
| 现有状态是否带有未来信息？ | 在已知终点阶段的新群体 Cuomo Day 2→3 上，秩 8 的缩秩 Ridge 用正确源状态得到 RMSE 0.29545，用同实验错配源时为 0.31803。源状态加训练平均变化达到 0.25212。这是群体表达读出的证据。 |
| 能否预测训练未见的阶段？ | 全局留出 Cuomo Day 3 时，仿射读出 RMSE 为 0.35993，沿用源状态为 0.34479。Jerber 排除共享供体编码后，R6 的收缩收益未复现。 |
| 能否递推？ | R6 在已知目标阶段的 Cuomo 两步组合验证中，组合标量头的 RMSE 为 0.27030，独立长跨度读出为 0.27073。两者都使用训练侧长跨度标签。R7 的六组合成案例中，绝对轨迹的可支持前缀为一步。共享仿射规律下的参考差分在验证的五步内保持可支持。 |

真实分析使用群体均值和研究侧低维读出。生产编码器的隐状态能否充分保留真实多步时间信息仍待验证。新版接口检查给定仿射律下的训练设计支撑。真实数据上的动态有效性还需用时间留出误差判断。

- R6 [时间外推报告](v5/r6_iterations/future/REPORT.md)和[聚合回执](v5/r6_iterations/future/result.json)。
- R7 [多步推演报告](v5/r7_identified_rollout/REPORT.md)、[实验协议](v5/r7_identified_rollout/PROTOCOL.md)和[聚合回执](v5/r7_identified_rollout/result.json)。

合成复现：在仓库根目录先运行 `python -m pip install -e .`，再执行 `python research/historical-versions/v5/r7_identified_rollout/replay_synthetic.py`。已核对 [replay_synthetic.py](v5/r7_identified_rollout/replay_synthetic.py) 存在（20 行，只读取同目录的 `result.json` 并调用 `run.py` 的 `controlled()`，不写文件、不读真实数据路径）。两点如实说明：其一，`run.py` 仍按旧布局用 `HERE.parents[2]` 推断项目根，迁移后该值指向 `research/`，因此必须先 `pip install -e .`（`pyproject.toml` 安装 `src` 包）或把仓库根加入 `PYTHONPATH`，否则 `from src.world import …` 会失败；其二，`run.py` 的 `main()` 中真实数据路径仍写作 `research/v5/…`、`research/v4/…`，若要重放真实数据需按上表改到 `research/historical-versions/v5|v4/…`。本次只做静态核对，未在本机实际执行复现（当前 `python` 环境未安装 `src` 包）。

---

## 按日期索引（历史实验）

本文件按研究日期列出每个实验的原始入口，用于追溯来源身份；同一实验的**主题位置**已写在其入口路径中。按问题阅读请回到 [研究主题导航](../README.md)，历史版本包见 [historical-versions](README.md)。

> 发布范围：GitHub 的 `research` 分支保存研究报告、协议、代码和部分小型结果或图表；大规模数据、模型权重和完整预测以原研究记录及授权服务器为准。部分历史报告引用了未随分支发布的原始数据、大型结果文件或图片，复现前应核对报告中的数据来源清单。

## 历史版本与早期验证

- [v4、v5 历史版本与 v5 时代早期验证入口](README.md)：`v4`、`v5` 版本包，以及 `phase4_r2`、`module_information_flow`、`mechanism_validation`、`remote_framework_validation`。
- [LatentCellWorld R7 多步状态与相对响应推演](v5/r7_identified_rollout/REPORT.md) · `v5`
- [LatentCellWorld · 五轮深度研究交付](v4/r3_deep/REPORT.md) · `v4`
- [LatentCellWorld v5 远程验证报告](remote_framework_validation/REPORT.md) · `remote_framework_validation`
- [LatentCellWorld v5 Phase IV-R2](phase4_r2/REPORT.md) · `phase4_r2`
- [LatentCellWorld v5 逐模块研究与信息流改进](module_information_flow/REPORT.md) · `module_information_flow`
- [LatentCellWorld 交互机制的可辨识性与跨环境验证](mechanism_validation/REPORT.md) · `mechanism_validation`

## 历史引用与断链说明

本次按主题重组时，现行报告、主题导航与脚本中的相对链接已更新。以下几类链接按原字节保留，不做改写：

| 位置 | 断链数量 | 原因与现行定位 |
|---|---:|---|
| `historical-versions/v4/r3_followup/**/R2_USER_REPORT.md` | 182 | R2 冻结副本保留原 R2 目录语境的相对路径；逐项现行定位见 [R2_LINK_MAP.md](phase4_r2/R2_LINK_MAP.md) |
| `shared-hidden-state/2026-12-07-Shared-Hidden-State-Dynamics/{v2,v3,v4}/*` | 42 | 冻结阶段报告保留迁移前相对层级；现行定位见 [FROZEN-REFERENCES.md](../shared-hidden-state/FROZEN-REFERENCES.md) |
| `historical-versions/{phase4_r2,v5,module_information_flow}/*` | 10 | 被 `SHA256SUMS`/`*.sha256` 锁定的历史报告保留旧 `../../src/…` 写法；旧写法与现行位置对照见 [historical-versions/README.md](README.md) |
| 其余实验包内的历史来源引用（`action-mechanism/…/framework-audit.md`、`midpoint-state/2026-12-02-response-memory/*PROTOCOL.md`、`world-model-core/…/state/*` 等） | 17 | 指向历史源码模块、`D:\cell\remote` 脚本或迁移前已不存在的文件，属原始来源身份，非现行入口 |

合计 251 条。现行入口（本文件、[README.md](../README.md) 与各主题 `README`/`REPORT`）没有断链；上述文件的内容与哈希未被本次整理改写。

## 2026-12-07

- [状态信息的可辨识性](../shared-hidden-state/2026-12-07-Predictive-State-Identifiability/REPORT.md) · `2026-12-07-Predictive-State-Identifiability`
- [原探针的误差根因诊断](../shared-hidden-state/2026-12-07-State-Root-Cause/REPORT.md) · `2026-12-07-State-Root-Cause`
- [共享隐状态动力学总览](../shared-hidden-state/2026-12-07-Shared-Hidden-State-Dynamics/REPORT.md) · `2026-12-07-Shared-Hidden-State-Dynamics`

## 2026-12-06

- [共享隐状态转移研究包](../shared-hidden-state/v6/README.md)：[共享转移三轮诊断](../shared-hidden-state/v6/shared-transition-three/REPORT.md) · [实测中态何时能改善下一步预测](../shared-hidden-state/v6/midpoint-restart/REPORT.md)

## 2026-12-05

- [群体功能读出三面板汇总](../second-action-decisions/README.md)
- [多步干预里，谱系联合状态到底能买到什么](../multistep-intervention/2026-12-05-marginal-joint-value/REPORT.md) · `2026-12-05-marginal-joint-value`
- [版本验证回执](../release-and-validation/2026-12-05-framework-convergence/verification.json) · `2026-12-05-framework-convergence`
- [谱系联合状态能否改善多步干预预测](../multistep-intervention/2026-12-05-belief-interventions/REPORT.md) · `2026-12-05-belief-interventions`

## 2026-12-04

- [LatentWorld 中态该保存什么](../midpoint-state/2026-12-04-world-core/REPORT.md) · `2026-12-04-world-core`
- [LatentWorld 4.1.0 发布与研究资料](../release-and-validation/2026-12-04-stage2-release/README.md) · `2026-12-04-stage2-release`
- [Stage 2 的动作差、计数误差与选错代价](../midpoint-state/2026-12-04-stage2-math50/REPORT.md) · `2026-12-04-stage2-math50`
- [Stage 2 修正方向的 100 轮研究](../midpoint-state/2026-12-04-stage2-direction100/REPORT.md) · `2026-12-04-stage2-direction100`
- [Stage 2 的预测中态能否帮助选第二个动作？](../midpoint-state/2026-12-04-stage2-amplitude50/REPORT.md) · `2026-12-04-stage2-amplitude50`
- [LatentWorld 第二核心研究](../second-action-decisions/2026-12-04-second-core/REPORT.md) · `2026-12-04-second-core`
- [LatentWorld 正式 RNA 预训练与时序微调数据集](../world-model-core/2026-12-04-pretrain-corpora/FORMAL.md) · `2026-12-04-pretrain-corpora`
- [固定第一步，单独检验实测中态能否支持第二次动作选择](../midpoint-state/2026-12-04-measured-readout50/REPORT.md) · `2026-12-04-measured-readout50`
- [LatentWorld 的 15 轮核心预测模块验证](../second-action-decisions/2026-12-04-innovation15/REPORT.md) · `2026-12-04-innovation15`
- [LatentWorld v4.1 五阶段算法改造](../midpoint-state/2026-12-04-five-phase/REPORT.md) · `2026-12-04-five-phase`
- [LatentWorld 的 EMA 教师消融](../release-and-validation/2026-12-04-core-validation/REPORT.md#ema-教师消融的设计和结果) · `2026-12-04-ema-ablation`
- [外部方向能确定多少隐状态，哪些中态变化值得带入下一步](../second-action-decisions/2026-12-04-direction20/REPORT.md) · `2026-12-04-direction20`
- [LatentWorld 的两种中态设计：用未来动作定义状态，用新观测修正推演](../second-action-decisions/2026-12-04-crossfield50/REPORT.md) · `2026-12-04-crossfield50`
- [LatentWorld 的核心模块验证与 EMA 教师移除](../release-and-validation/2026-12-04-core-validation/REPORT.md) · `2026-12-04-core-validation`
- [给同一谱系生成一群可能的后代](../world-model-core/2026-12-04-core-confirm/REPORT.md) · `2026-12-04-core-confirm`
- [CHLA-9 的第二药翻转能否从实测中态读出](../midpoint-state/2026-12-04-chla-readout100/REPORT.md) · `2026-12-04-chla-readout100`
- [首段预测的群体变化能否改善下一步分支预测](../midpoint-state/2026-12-04-branch-learning/REPORT.md) · `2026-12-04-branch-learning`

## 2026-12-03

- [LatentWorld 第二动作模块 · 100 轮研究结果](../second-action-decisions/2026-12-03-stage2-core100/REPORT.md) · `2026-12-03-stage2-core100`
- [重复测量能否让两个 24 小时转移胜过直接预测 48 小时？](../state-prediction/2026-12-03-reliability10/REPORT.md) · `2026-12-03-reliability10`
- [LatentWorld Stage 2 研究：从给药前状态预测首段群体偏差](../state-prediction/2026-12-03-origin30/REPORT.md) · `2026-12-03-origin30`
- [首段前的观测能区分哪些未来](../state-prediction/2026-12-03-origin-information50/REPORT.md) · `2026-12-03-origin-information50`
- [从起点预测的中态，能否改善第二动作的效果差](../midpoint-state/2026-12-03-midstate150/REPORT.md) · `2026-12-03-midstate150`
- [冻结共同响应后的第二动作诊断](../midpoint-state/2026-12-03-midpoint-diagnosis100/REPORT.md) · `2026-12-03-midpoint-diagnosis100`
- [从起点 RNA 能推出哪一部分 24 小时群体特异变化？](../state-prediction/2026-12-03-increment10/REPORT.md) · `2026-12-03-increment10`
- [两次 24 小时隐状态转移能否超过 48 小时直达](../state-prediction/2026-12-03-horizon10/REPORT.md) · `2026-12-03-horizon10`
- [冻结中态修正后的第二动作选择验证](../multistep-intervention/2026-12-03-functional-branch30/REPORT.md) · `2026-12-03-functional-branch30`
- [LatentWorld 当前框架与能力边界](../release-and-validation/2026-12-03-framework-review/REPORT.md) · `2026-12-03-framework-review`
- [LatentWorld 的预测中态能否支撑下一次动作](../multistep-intervention/2026-12-03-follow50/REPORT.md) · `2026-12-03-follow50`
- [LatentWorld 的起点、时间与可复用状态](../time-and-dynamics/2026-12-03-dynavelo-pilot/REPORT.md) · `2026-12-03-dynavelo-pilot`
- [用真实后续动作检验细胞世界模型的隐状态转移](../multistep-intervention/2026-12-03-cv-branch30/REPORT.md) · `2026-12-03-cv-branch30`
- [LatentWorld Stage 2：预测中态与下一步药物动作](../second-action-decisions/2026-12-03-culture30/REPORT.md) · `2026-12-03-culture30`

## 2026-12-02

- [30 轮后，世界模型能从同一起点推演到哪里](../world-model-core/2026-12-02-world30/REPORT.md) · `2026-12-02-world30`
- [LatentWorld v4.0.0 · 预测的中间状态能否决定下一动作](../world-model-core/2026-12-02-v4-integration/REPORT.md) · `2026-12-02-v4-integration`
- [非配对多模态细胞能为世界模型学到什么](../world-model-core/2026-12-02-unpaired-training/REPORT.md) · `2026-12-02-unpaired-training`
- [LatentWorld 应怎样表示时间](../time-and-dynamics/2026-12-02-time-model/REPORT.md) · `2026-12-02-time-model`
- [LatentWorld 的物理时间、隐状态和连续动力学：四项各十轮](../time-and-dynamics/2026-12-02-time-core/REPORT.md) · `2026-12-02-time-core`
- [真实时间与潜时间怎样接入同一个细胞世界模型](../time-and-dynamics/2026-12-02-time-adapter/REPORT.md) · `2026-12-02-time-adapter`
- [LatentWorld 三项研究的三十轮检验](../world-model-core/2026-12-02-three-tests/REPORT.md) · `2026-12-02-three-tests`
- [预测出的细胞状态能否作为下一次干预的起点？](../midpoint-state/2026-12-02-state-reuse/REPORT.md) · `2026-12-02-state-reuse`
- [哪些细胞状态变化可以传给下一次干预](../multistep-intervention/2026-12-02-staged-world/REPORT.md) · `2026-12-02-staged-world`
- [第三阶段验收：预测中态保留了什么，能否用它选下一个动作？](../state-prediction/2026-12-02-stage3-evidence/REPORT.md) · `2026-12-02-stage3-evidence`
- [第一步中态能否保住群体特异响应](../midpoint-state/2026-12-02-response-memory/REPORT.md) · `2026-12-02-response-memory`
- [让潜在阶段进入可继续推演的细胞群体状态](../multistep-intervention/predictive-branches/REPORT.md) · `2026-12-02-predictive-branches`
- [实测 RNA、ATAC 与潜在进度对群体未来预测的贡献](../time-and-dynamics/2026-12-02-modal-clock-server/REPORT.md) · `2026-12-02-modal-clock-server`
- [潜时间如何帮助隐空间世界模型预测真实未来](../time-and-dynamics/2026-12-02-latent-time10/REPORT.md) · `2026-12-02-latent-time10`
- [LatentWorld 能从观测中学到多少群体动力学？](../time-and-dynamics/2026-12-02-joint-dynamics/REPORT.md) · `2026-12-02-joint-dynamics`
- [LatentWorld 首版核心合并与十轮架构实验](../world-model-core/2026-12-02-core-integration/REPORT.md) · `2026-12-02-core-integration`
- [预测中态是否保住了下一动作所需的分支信息](../multistep-intervention/branch-contrast/REPORT.md) · `2026-12-02-branch-contrast`

## 2026-12-01

- [LatentCellWorld 能否用尚未辨清的机制选择动作？](../action-mechanism/2026-12-01-supported-decisions/REPORT.md) · `2026-12-01-supported-decisions`
- [十轮实测：隐状态多步预测与同一细胞系内选药](../state-prediction/2026-12-01-server-rollout/REPORT.md) · `2026-12-01-server-rollout`
- [预测中间群体能否承接下一次干预](../state-prediction/2026-12-01-predictive-state/REPORT.md) · `2026-12-01-predictive-state`
- [普通 RNA 群体快照能支持多远的未来预测](../state-prediction/2026-12-01-partial-observation/REPORT.md) · `2026-12-01-partial-observation`
- [从单步群体状态预测到多步干预推演](../multistep-intervention/early-multistep-experiments/REPORT.md) · `2026-12-01-multistep-intervention`
- [从观测中学到的交互规则，能否冻结后生成新的生物状态？](../action-mechanism/2026-12-01-frozen-interactions/REPORT.md) · `2026-12-01-frozen-interactions`
- [LatentCellWorld 能否学到可跨起点复用的动作机制？](../action-mechanism/2026-12-01-celcomen-mechanism/REPORT.md) · `2026-12-01-celcomen-mechanism`

## 已移出本地的服务器镜像资产（2026-12-08）

为精简本地体积，以下两个 SE-600M 预训练权重在 2026-12-08 只读核对「本地与服务端 SHA-256 完全一致」后从本地移出，恢复路径为 AutoDL 服务器；本地保留 `SHA256SUMS`、`config.yaml`、模型许可与来源台账。

| 本地原路径 | 大小（字节） | SHA-256 | 服务端恢复路径 |
|---|---:|---|---|
| `resources/se600m/model.safetensors` | 2,860,276,816 | `3ebec58bd9e9c07f0a76de25b900dad13d015768fbff1e68e5dcbdfb3b2245de` | `/root/autodl-tmp/latentcellworld_phase4_r2_20261130/resources/se600m/model.safetensors` |
| `resources/se600m/protein_embeddings.pt` | 410,886,729 | `a210e1cc7901513999b2bca3836ba9e2f203cd008be4e9a9d6412a2267de9748` | `/root/autodl-tmp/latentcellworld_phase4_r2_20261130/resources/se600m/protein_embeddings.pt` |

注意：`phase4_r2/SHA256SUMS` 与 `resources/se600m/SHA256SUMS` 是在裁减前冻结的清单，仍列出上述两个文件；逐项校验时这两个条目应按「已移出、服务端恢复」处理，其余条目保持原字节。删除回执见项目根 `.codex/organization-research/delete-manifest-legacy-assets.json`。
### 本地大型数据集

项目本地 `datatset/` 原有 15 个数据资源目录（39 个文件，108,482,980,954 字节）已于 2026-12-09 移出，完整保存在授权服务器 `/root/autodl-tmp/datatset/`。逐文件 SHA-256 对账（服务器 35 个既有文件全部同哈希，PRISM-19Q4 4 个文件补传后同哈希）与恢复说明见 [datatset/README.md](../../datatset/README.md)。因此历史报告里指向本地 `datatset/...` 的路径是当时本地运行记录；在服务器上运行时使用 `/root/autodl-tmp/datatset/...`。
