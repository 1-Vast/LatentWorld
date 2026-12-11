# 发布与独立验证总报告

本主题汇总「当前框架到底能做什么」的发布口径、服务器独立复核与真实数据验证，覆盖四个阶段：**框架评审与 v4.0.0 核心评价发布**（2026-12-03）、**核心模块验证与 EMA 教师移除**（2026-12-04）、**4.1.0 发布与真实数据验证**（2026-12-04）、**4.1.1 服务器复核**（2026-12-05）。本报告只转写各归档报告、回执与协议中出现的数字和结论；标注「未核实」处表示给定材料没有记录，或需要授权服务器上的权重与原始数据才能重算。按日期检索见[历史版本与早期验证](../historical-versions/README.md)，研究总入口见[研究 README](../README.md)。

## 1. 发布版本与代码身份

| 发布批次 | 日期 | 版本号 | 提交 | 指纹 | 全量测试 | 回执 |
|---|---|---|---|---|---|---|
| 框架评审 · 核心评价发布 | 2026-12-03 | 软件 **v4.0.0**（[框架评审报告](2026-12-03-framework-review/REPORT.md) 标题行） | 本批材料未记录（未核实） | Jerber 归档 `52272eb2…`、权重 `fbc4814a…`（[release-verification.json](2026-12-03-framework-review/release-verification.json)） | 发布前 131 项通过 → 发布后 **149 项通过** | [RELEASE.md](2026-12-03-framework-review/RELEASE.md) |
| 核心模块验证 · EMA 教师移除 | 2026-12-04 | 本批材料未记录（未核实） | `1af42ccdb4535f075724900fae83befd5aa0550e`（[核心验证报告](2026-12-04-core-validation/REPORT.md) 第 4 节标注为 GitHub 主分支提交） | 新父权重 SHA-256 `d019ded00d…`（[ema-gate.json](2026-12-04-core-validation/ema-gate.json)） | 工作代码 **170 passed in 9.44s**（[core-tests.txt](2026-12-04-core-validation/core-tests.txt)）；正式提交 **170 passed in 9.42s**（[published-core-tests.txt](2026-12-04-core-validation/published-core-tests.txt)） | [核心验证报告](2026-12-04-core-validation/REPORT.md) |
| 4.1.0 发布 | 2026-12-04 | **4.1.0** | 本回执未记录（未核实） | `latent_cell_world-4.1.0-py3-none-any.whl` SHA-256 `5ae5c6489dfa476858f1cfe51a72ae494c7677af923668dc16c4ece4cf5fd5e7`；另记录 64 个源文件哈希 | **168 passed / 0 failed / 0 skipped in 9.55s** | [validation/release.json](2026-12-04-stage2-release/validation/release.json) |
| 4.1.1 服务器复核 | 2026-12-05 | **4.1.1** | `bff92e7dccd1f3be0af5d3dd0910205b99edf81d` | 代码包 SHA-256 `93258c0ddf2a337f9242d00204f545883d278be166a531c991f73d873c37f08f` | **184 passed in 9.74s** | [verification.json](2026-12-05-framework-convergence/verification.json) |

4.1.0 的发布环境同时记录为 Python 3.10.8、PyTorch 2.5.1+cu121、NVIDIA GeForce RTX 4090（真实数据路径用 CPU），并保留 8 个正式入口命令（`evaluate-decisions`、`evaluate-rollout`、`fit`、`fit-transition`、`predict`、`pretrain`、`rollout`、`screen`）与两个 `lcwm.world.v5` 历史检查点格式。**提交号只在 4.1.1 回执与本轮核心验证报告中出现**：4.1.0 回执没有 Git 提交字段，4.0.0 只有报告口径，二者的提交号「未核实」；版本内容以 [CHANGELOG](../../CHANGELOG.md) 记录为准。`release.json` 中的 64 个源文件哈希逐文件列出 `main.py`、`pyproject.toml`、`src/` 与 `tests/` 下的文件，可用于核对发布包身份。

## 2. 验证范围与对照

### 2.1 全量测试

- 4.0.0 发布：同一环境分别运行发布前与发布后测试，**131 → 149** 项通过（[RELEASE.md](2026-12-03-framework-review/RELEASE.md)、[release-verification.json](2026-12-03-framework-review/release-verification.json)）。
- 去 EMA 核心：授权服务器对工作代码与正式提交各跑一次，**170 项**通过（[core-tests.txt](2026-12-04-core-validation/core-tests.txt) 为 9.44s，[published-core-tests.txt](2026-12-04-core-validation/published-core-tests.txt) 为 9.42s）。
- 4.1.0：**168 passed，0 failed，0 skipped，9.55s**（[validation/release.json](2026-12-04-stage2-release/validation/release.json)）。
- 4.1.1：**184 passed in 9.74s**（[verification.json](2026-12-05-framework-convergence/verification.json)）。

### 2.2 真实数据重放

- **Jerber 自然发育 RNA**：300 条边构成 150 条两步轨迹，7 个留出供体做错配比较；同一冻结权重、同一输入重放发布前后，**351 个既有数值完全一致**；37 个首段及重启指标与独立算法最大差 **4.924960461671901 × 10⁻⁸**；本供体实测中态重启 RMSE **1.083358633361693**，错换供体 **1.0872386025112732**；可选板层数为 0、末端动作对改变数为 0。归档 SHA-256 `52272eb2…`、检查点 SHA-256 `fbc4814a…`（[release-verification.json](2026-12-03-framework-review/release-verification.json)）。
- **Howard 连续成像**：3 块整板留出、72 个物理孔，按板、真实时长、处理臂分成 6 组；首段预测相对各组平均变化的孔间 R² 为 **−0.017096594827563205**（归档 **−0.017096594827563427**），重算与归档最大差 **2.220446049250313 × 10⁻¹⁶**（同文件）。
- **Busch 克隆 RNA 与功能**：8 个训练克隆、5 个留出克隆、20 个候选、6 种方法；**126 项**功能指标及参照核对最大差 **1.4210854715202004 × 10⁻¹⁴**；同输入事后最低平均遗憾 **0.044618776429891226**；两次技术重复最佳动作一致率 **0.2**（同文件）。
- **Yang/Howard 首段偏差**：从原始表复算 **216** 项首段变化与 **27** 项评分，差均为 0；144 项探索性分解核对最大差 **6.661338147750939 × 10⁻¹⁶**；替换全部留出标签再拟合后预测差为 0；4 项预设检验中 1 项通过点估计、总体门槛 `gate=false`（`origin-verification` 与 `origin-components`，同文件）。
- **去 EMA 核心**：Cuomo 30 + Jerber 30 共 **60 个旧检查点**的起点、开环与实测重启预测与归档最大差为 **0**；另在 Tabula 上 16 步预训练、Cuomo/Jerber 各训练 16 步并生成有限值两步留出预测；独立审计从源矩阵重新聚合 **242 条轨迹、726 个群体时点**并逐一重放，同输入岭经独立 SVD 复算最大差 **2.89 × 10⁻¹⁵**，标签替换试验中两模型共 **458 个**权重或缓冲张量一致（[核心验证报告](2026-12-04-core-validation/REPORT.md)）。
- **4.1.0 真实数据**：A375 两组两段记录的隐状态复用最大差为 **0**，新版解码群体 RNA 均值与历史预测最大绝对差 **< 7.2 × 10⁻⁷**；两项功能研究经正式 `evaluate-decisions` 接口复核 **2,709 个数值**；前两份研究原有独立复跑核对 **16 份逐字节一致的 JSON** 与 **81 个最大差为零的数组**（[validation/README.md](2026-12-04-stage2-release/validation/README.md)、[EVIDENCE.md](2026-12-04-stage2-release/EVIDENCE.md)）。
- **4.1.1 服务器复核**：D9 谱系（`D9_umbilical_lineage`）四组（合格留出克隆 DMSO-A 280、DMSO-B 352、UM171-A 167、UM171-B 244）的同克隆 NLL 分别为 **1.66596、1.52359、1.39480、1.64620**，无观测 NLL 分别为 **2.15202、2.00420、1.74713、2.14009**，与归档 NLL 的最大差分别为 0、4.44×10⁻¹⁶、2.22×10⁻¹⁶、0；Jerber 7 条完整测试轨迹、14 条记录、形状 [14, 64]，表达均值与隐均值的归档最大差均为 **0**；Cuomo 24 条完整轨迹、形状 [24, 2, 128]、预测小时 [24, 48]，归档最大差 **9.5367431640625 × 10⁻⁷**；A549 药筛 20 条留出动作记录、5 种药、11 个秩组（最大组 10）、时长 [24, 48]，未知起始小时被保留、组内来源与时长一致（[verification.json](2026-12-05-framework-convergence/verification.json)）。该回执的 Jerber 检查点 SHA-256（`fbc4814a…`）与 2026-12-03 的 [release-verification.json](2026-12-03-framework-review/release-verification.json) 完全相同，可作为两次回执之间的身份交叉核对。

### 2.3 同样本比较

- **Jerber 六项 RNA 对照**（同一 7 个留出供体、同一冻结权重与基因面板）：直接岭回归 **0.25647**、开环 **1.05841**、跳过首段特异更新 **1.05838**、错换预测位移 **1.05862**、实测中态重启 **1.08336**、错换实测中态 **1.08724**；该表动作分支覆盖为 0。旧版与新版评价器重跑后原报告的 **633 个叶值逐项相同**（[MATCHED-CHECKS.md](2026-12-03-framework-review/MATCHED-CHECKS.md)、[six_method_receipt.json](2026-12-03-framework-review/six_method_receipt.json)）。
- **Busch 功能损失**：8 个训练克隆冻结共同策略，5 个留出克隆、20 个候选、两套剂量汇总共复核 **60 项**数值；主剂量下完整菜单用实测中态相对共同策略的遗憾减少量为 0、新增量 **0.04848** 个归一化毒性百分点；另一技术重复两方向平均遗憾 **0.14564**；八剂量平均时首选一致但实测中态平均遗憾增加 **10.27570** 个百分点（[MATCHED-CHECKS.md](2026-12-03-framework-review/MATCHED-CHECKS.md)）。
- **CHLA-9 中态对照**：完整留出两条谱系后共 **156 条**入折留出记录；把本培养预测的首段位移换成另一培养的位移后，**156/156** 条的首选相同（[核心验证预测报告](2026-12-04-core-validation/predictive/REPORT.md)）。
- 两项 100 轮研究（有补测/无补测）的数值不能相减当作「补测的因果收益」，只能按各自协议并列比较（[EVIDENCE.md](2026-12-04-stage2-release/EVIDENCE.md)）。

## 3. 关键结论与数值

| 任务与条件 | 对照 | 结果（RMSE／遗憾等，越低越好） | 来源 |
|---|---|---|---|
| 成脂诱导 48h 两步预测（4 项独立研究，每折 2 拟合、1 开发、1 整研究外测；64 个动态基因；研究等权） | 跳过首段群体特异更新／同配置直达／单独调参直达／全 64 基因岭 | 两步 **0.76838**；跳过 0.78278；直达 0.79769；调参直达 0.79843；全维岭 0.86636 | [核心验证报告](2026-12-04-core-validation/REPORT.md)、[逐研究复核](2026-12-04-core-validation/evidence/existing-positive.md) |
| 同上，改用按哈希选的 64 个基因 | 同上 | 两步 **0.51686**；全维岭 **0.49978** | 同上 |
| 隐藏起始日、48h 群体 RNA（早期心肌 13 人／CD4 T 22 人／未刺激 T 4 人／同钟点采血 14 人／无药大鼠 6 只） | 固定候选只改阶段权重的误差下界 vs 同输入强直达 | 下界 0.80196 / 0.34612 / 0.79762 / 1.74441 / 0.61688；直达 **0.74761** / **0.29598** / **0.46332** / **0.60725** / **0.52047** | [时钟报告](2026-12-04-core-validation/clock/REPORT.md)、[clock/verification.json](2026-12-04-core-validation/clock/verification.json) |
| CHLA-9 第二动作功能菜单（7 条谱系、33 份 48 药菜单、156 条折内记录） | 共同动作排序／全转录组直达／本人预测中态／错换预测位移 | 本人实测中态 **0.09261**；共同排序 0.13420；直达 0.12199；预测中态 0.10297；错换 0.10576 | [EVIDENCE.md](2026-12-04-stage2-release/EVIDENCE.md) |
| A375 两段真实分支（72h 中态 + 72h 撤药/换药；2 组记录） | 跳过首段／实测中态重启／零差 | 开环 **0.37844**；跳过 0.41766；实测重启 0.42031；零差 0.31535 | [validation/README.md](2026-12-04-stage2-release/validation/README.md) |
| A549 sci-Plex 两段（10 条留出路径、5 种留出药；24h + 48h 同药） | 正式 `evaluate-rollout` 入口 | 分组 RNA RMSE **1.02514**（训练参考标准化表达） | 同上 |
| Jerber 留出 7 供体两步预测 | 实测中态重启／错换供体 | 重启 **1.08336**；错换 1.08724 | [release-verification.json](2026-12-03-framework-review/release-verification.json) |
| Howard 三整板 72 孔 | 本孔 vs 同条件错孔；开环 vs 只换实测中态 | 同模型本孔 **0.13783**、错孔 0.15272；同一开环读出 0.42954 → 0.21293；首段板内中心化 R² **−0.0171** | [框架评审报告](2026-12-03-framework-review/REPORT.md) |
| Busch 5 留出克隆、20 药菜单 | 事后最低平均遗憾下界／冻结共同响应／实测中态 | 下界 **0.04462**（共同响应恰好达到）；实测中态 0.09310；两药遗憾 1.41881→**1.24525**（错换 1.60915）；12 置换精确 p=0.25 | [框架评审报告](2026-12-03-framework-review/REPORT.md)、[MATCHED-CHECKS.md](2026-12-03-framework-review/MATCHED-CHECKS.md) |
| Yang/Howard 首段四预设检验（3 块新板、72 孔） | 训练共同变化 vs 加入预测偏差 | 全局 RMSE 0.59701 → 0.59880；仅 BT474 24h 点估计过阈（0.06853→0.06847，区间跨零）；板内孔间 R² 0.0035 | [框架评审报告](2026-12-03-framework-review/REPORT.md) |
| 既有留出剂量实验再评分（3 系统、2 亲本、27 菜单、81 轮换；第 14 天决策） | 共同策略／预测中态／跳过个体更新 | 遗憾 共同 0.05240；预测中态 **0.03494**；跳过 **0.03494**；改选 0、纠正 0、变差 0 | [prior-decision-control.json](2026-12-05-framework-convergence/prior-decision-control.json) |

## 4. 负结果与限制

- **新预测模块的三项要求均为零**：核心验证明确「独立算法新意、稳定超过强直达、并能靠预测中态选择第二动作」三项目前没有达到的模块；有性能证据的只有分段状态更新在限定成脂任务上的收益（[核心验证报告](2026-12-04-core-validation/REPORT.md)）。
- **EMA 教师收益小且不稳定**：历史三种子消融中，使用 EMA 对 Cuomo、Jerber 两步开环 RMSE 的相对改善仅 **0.56%**、**0.29%**；Jerber 三个种子中有一个上升 **0.00480**；Jerber 最远点隐状态直达无教师 **0.13248** 优于有教师 **0.14472**；Tabula 静态盲测两版差约 **0.00093**（[ema-ablation 说明](2026-12-04-core-validation/REPORT.md#ema-教师消融的设计和结果)、[results.json](2026-12-04-core-validation/ema-ablation/results.json)）。
- **阶段估计不是瓶颈**：五个队列即使事后逐例使用最有利的阶段权重仍落后同输入强直达；投影读出增益在确认集未复现（早期心肌 6 名新供体两方向融合 0.80423 vs 强直达 **0.75916**；32/32 组随机方向不劣于真实方向；Cuomo 3 场培养两方向融合 0.10217 vs 单一比例 **0.10077**）（[时钟报告](2026-12-04-core-validation/clock/REPORT.md)）。
- **CHLA-9 位移更准但不改选**：本人预测首段位移 RMSE 0.93012，优于同条件平均位移 0.95722，交互差 +0.00053 且区间含 0；**121/156** 条记录即使事后任选权重也无法改善共同策略；候选权重只能让 1–3 种药成为首选；预测与错换位移的首选在 156/156 条记录上相同（[预测报告](2026-12-04-core-validation/predictive/REPORT.md)）。
- **两维状态与晚段方向只在个别面板有效**：A549 二维状态 0.19978 优于同秩直达 0.23774，但普通蒸馏 0.17692、全输入核岭 0.15071、普通两段岭 **0.14913** 更优；LARRY 0.94230 落后共同参照 0.70122；晚段位移轴在成肌新外部来源上选中零修正（[预测报告](2026-12-04-core-validation/predictive/REPORT.md)、[transport 报告](2026-12-04-core-validation/evidence/transport/REPORT.md)）。
- **真实数据重放只覆盖各自条件**：Howard 开环在单孔终点上同时优于直达、跳过和错换者为 **0/3** 板；Hsu 每臂留一孔得 81 种组合但未增加物理重复；sci-Plex 证据仅覆盖同药持续暴露且可能含板效应；Yang 与 Howard 共享实验来源、不能视为独立实验室重复（[框架评审报告](2026-12-03-framework-review/REPORT.md)）。
- **无补测/有补测两项研究不可直接相减**：100 轮研究的设计、阶段范围、可见测量与加权不同，两列数值不能用于估计补测的因果收益；有补测 9 对中本人实测、预测中态与跳过更新各只有 2 对同时命中整张药单，无补测 14 对中严格翻转 0 对；外部类器官实测中态严格翻转 0/2；Busch 复筛判对 5/35（同输入直达 6/35）、反向验证 0/35，仅来自四个克隆（[EVIDENCE.md](2026-12-04-stage2-release/EVIDENCE.md)）。
- **4.1.1 的 prior-decision-control 不是新发布运行**：该回执明确「Previously scored held-out-dose experiment, evaluated at the day-14 decision. This is not a new release run.」；预测中态与跳过更新的选药完全一致（改选/纠正/变差均为 0），只能说明这一次留出剂量实验里预测状态没有带来差异（[prior-decision-control.json](2026-12-05-framework-convergence/prior-decision-control.json)）。
- **本机重算范围有限**：权重、原始矩阵与完整预测保存在授权服务器，本地只保留报告、协议、小型结果与回执；除回执自记的复算差外，本文数值无法在本地独立重算（未核实）。

### 材料缺口与未核实项

- 4.0.0 与 4.1.0 的 Git 提交号没有记录在本主题归档中；4.1.0 只有 wheel 与源文件哈希，4.0.0 只有输入/权重指纹。
- `2026-12-05-framework-convergence/` 只有 [verification.json](2026-12-05-framework-convergence/verification.json) 与 [prior-decision-control.json](2026-12-05-framework-convergence/prior-decision-control.json) 两个回执，没有本目录的 README/REPORT；其说明性文字只出现在主题[导航](README.md)与项目 [CHANGELOG](../../CHANGELOG.md) 的 4.1.1 条目。
- 4.1.0 的 `main.py`、`src/`、`tests/` 哈希与 wheel 指纹只能核对回执内部的自洽性；本主题归档中没有保存当时的 wheel 与发布包，无法在本机逐文件比对（未核实）。
- 4.1.1 回执没有记录运行命令与数据路径（未核实）。
- 本报告表格中的数值均按「同一行内比较」转写；不同面板、单位与评分目标（标准化表达、归一化存活读数、归一化毒性百分点等）不可跨行比较。

## 5. 事实覆盖表

| 事实 | 覆盖来源 | 核对状态 |
|---|---|---|
| v4.0.0 发布口径与能力边界 | [框架评审报告](2026-12-03-framework-review/REPORT.md)、[RELEASE.md](2026-12-03-framework-review/RELEASE.md) | 报告与回执一致；无独立 release.json |
| 发布前后 131→149 项测试 | [release-verification.json](2026-12-03-framework-review/release-verification.json) | 回执直记 |
| Jerber 351 项一致、37 项指标差 < 5×10⁻⁸ | 同上 | 回执直记；原始权重在服务器 |
| Howard 3 板 72 孔板内中心化 R² 与 2.22×10⁻¹⁶ 复算差 | 同上 | 回执直记 |
| Busch 126 项功能核对与 0.04462 下界 | 同上、[receipt.json](2026-12-03-framework-review/receipt.json) | 回执直记 |
| 216 项首段复算差为零、4 项检验 1 项过阈 | 同上 | 回执直记；`gate=false` |
| 六种 RNA 方法同样本比较与 633 叶值 | [MATCHED-CHECKS.md](2026-12-03-framework-review/MATCHED-CHECKS.md)、[six_method_receipt.json](2026-12-03-framework-review/six_method_receipt.json) | 回执直记 |
| 成脂两步预测与误差下界 | [核心验证报告](2026-12-04-core-validation/REPORT.md)、[clock/verification.json](2026-12-04-core-validation/clock/verification.json) | 报告与回执一致 |
| EMA 消融两臂数值与区间 | [ema-ablation/结果](2026-12-04-core-validation/ema-ablation/results.json)、[消融协议](2026-12-04-core-validation/ema-ablation/PROTOCOL.md) | 报告与结果文件一致；重训需服务器档案 |
| 去 EMA 后 60 检查点重放与 170 项测试 | [ema-gate.json](2026-12-04-core-validation/ema-gate.json)、[core-tests.txt](2026-12-04-core-validation/core-tests.txt) | 回执直记 |
| 4.1.0 版本、wheel 指纹、168 项测试、64 源文件哈希 | [validation/release.json](2026-12-04-stage2-release/validation/release.json) | 回执直记；wheel 文件不在本地 |
| A375 状态复用、A549 两段 RMSE 1.02514、2,709 项核对 | [validation/README.md](2026-12-04-stage2-release/validation/README.md)、[validation/world.json](2026-12-04-stage2-release/validation/world.json)、[validation/decisions.json](2026-12-04-stage2-release/validation/decisions.json) | 回执直记；原始数据在服务器 |
| 两项 100 轮研究对照与来源 SHA-256 | [EVIDENCE.md](2026-12-04-stage2-release/EVIDENCE.md)、[evidence.json](2026-12-04-stage2-release/evidence.json) | 汇总与指纹直记 |
| 4.1.1 版本、提交、184 项测试与四类重放 | [verification.json](2026-12-05-framework-convergence/verification.json) | 回执直记；无本目录说明文件 |
| 既有留出剂量实验再评分 | [prior-decision-control.json](2026-12-05-framework-convergence/prior-decision-control.json) | 回执直记；明示非新运行 |

## 6. 复核入口

- **v4.0.0 框架评审**：`verify_claims.py`、`verify_rollout_release.py`、`verify_plate_release.py`、`verify_decision_release.py`、`verify_six_method_paths.py`（均在 [2026-12-03-framework-review](2026-12-03-framework-review/REPORT.md) 目录内）；工作目录 `/root/autodl-tmp/lcw_core_release_20261203`，报告总入口 `/root/autodl-tmp/lcw_framework_review_20261203/`（[REMOTE-ARTIFACTS.md](2026-12-03-framework-review/REMOTE-ARTIFACTS.md)）。
- **核心模块验证**：`clock/verify.py`、`clock/verify_projected.py`、`ema-ablation/verify.py`、`evidence/transport/run.py`、`predictive/verify.py`、`predictive/coordinate_audit.py`、`support/verify_support.py`；服务器目录见[核心验证报告](2026-12-04-core-validation/REPORT.md)「服务器记录」一节（`/root/autodl-tmp/lcw_noema_gate_20261204…`、`lcw_core_clock_20261204…`、`lcw_predictive_distance_20261204a`、`lcw_core_innovations…`）。
- **4.1.0 发布**：`validation/verify_world.py`、`validation/verify_menus.py`、根目录 `verify_evidence.py`；服务器 `/root/autodl-tmp/lcw_world_release_20261204_verify`（[validation/README.md](2026-12-04-stage2-release/validation/README.md)）。
- **4.1.1 复核**：回执见 [verification.json](2026-12-05-framework-convergence/verification.json)；该目录没有另行保存复核脚本或 README，回执记录了各面板的检查点与输入 SHA-256，但未记录运行命令与数据路径（未核实）。

## 实验包清单

| 实验包 | 回答的问题 | 入口 |
|---|---|---|
| `2026-12-03-framework-review` | 当前框架与能力边界（发布回执与同样本比较） | [REPORT](2026-12-03-framework-review/REPORT.md) |
| `2026-12-04-core-validation` | 核心模块验证与 EMA 教师移除 | [REPORT](2026-12-04-core-validation/REPORT.md) |
| `2026-12-04-stage2-release` | 4.1.0 发布与研究资料 | [REPORT](2026-12-04-stage2-release/README.md) |
| `2026-12-05-framework-convergence` | 4.1.1 服务器复核回执 | [REPORT](2026-12-05-framework-convergence/verification.json) |
