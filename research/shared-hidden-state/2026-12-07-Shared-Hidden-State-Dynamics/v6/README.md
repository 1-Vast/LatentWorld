# v6 · 共享隐状态动力学（续 LW-STATE-007）

工作树 `D:\cell`（分支 `world`），本目录文件全部为新增、未提交。
远端作业根：`/root/autodl-tmp/lw_v6_20261208/`（`code/ evidence/ prep/ runs/`）。

服务器核对、记录更正和适用边界见 [实验记录差异与服务器核对](SERVER_RECONCILIATION.md)。

## 状态

| 项 | 状态 | 位置 |
|---|---|---|
| 连接 / 环境 / 资产 / 冒烟 | ✅ 准备完成 | `PREP_REPORT.md`、`ENVIRONMENT.md`、`DATA_INVENTORY.md`、`RUNBOOK.md` |
| 研究纲领（20 轮，主线=三问） | ✅ 已立并改版 | `RESEARCH_PLAN.md` |
| 备忘录核对（4 项 DOI + 逐条证据） | ✅ 已核 | `MEMO_RECONCILIATION.md` |
| 文献（三条线） | ✅ 已汇总，**均为片段级未核实** | `literature/LITERATURE_DIGEST.md` |
| **R1 · E17 能量/对齐分解 + 两条上界** | ✅ 已执行（18.7 s） | `E17_REPORT.md`、`PROTOCOL_E17.md`、`evidence/e17_report_revised.json` |
| R2 · 能量闸门 | ✅ 已执行（242 s）→ **不成立**，固定比例对照最大平均收益约 0.3% | `R2_REPORT.md`、`PROTOCOL_R2.md`、`evidence/r2_report.json` |
| R4a · 离散度前置检验 | ✅ 已执行（CPU）→ 离散度带窗特有信息，线性读出兑现 +3.6%（区间跨 0） | `R4A_REPORT.md`、`evidence/r4a_report.json` |
| R4b · 分布状态转移训练 | ⏳ 门槛已预注册，待开 | `R4A_REPORT.md` §5 |
| E01 · 冻结形状干预 | ✅ 已执行（76 窗）→ 价值全在均值，形状 oracle −0.02%；转移头保均值 4.5e−4 | `E01_REPORT.md`、`PROTOCOL_E01.md`、`evidence/e01_*.json` |
| E00 · 状态契约审计 | ✅ 已完成（I1/I2/I3 三实现分开登记） | `STATE_CONTRACT_AUDIT.md` |
| E10 · 独立数据准入 | ✅ 已执行 → 5 个 GEO 号全部真实；GSE136314 / GSE222368 / GSE264678 三条优先；判决 PARTIAL（细胞数/重复数/解复用未确认） | `DATA_AUDIT.md` |
| E04 · 可预测的群体特异变化 | ✅ 已执行（76 窗/9 组）→ 静态偏移 +6.79%，置换 −2.07%；偏差变化 −43.74% | `E04_REPORT.md`、`evidence/e04_report.json` |
| E05 · B0–B7 匹配对照 | 🟡 已实现并经独立评审修订（rev 2，修掉 5 处会造成假阴性的 bug），**未执行**（执行通道受限，见 `PROTOCOL_BRANCH.md` §6） | `E05_REVIEW.md`、`PROTOCOL_BRANCH.md` §5 |
| 十二问验收矩阵 | ✅ 已填（含证据编号与"还缺什么"） | `ACCEPTANCE_MATRIX.md` |
| 数学形式 | ✅ 三量职责与四条可判定命题 | `MATHEMATICS.md` |
| 失败假设登记 | ✅ F1–F5 判负，写明不得重启的路线 | `FAILED_HYPOTHESES.md` |
| 文献核实（第 2 轮） | ✅ 半群来源 arXiv:2605.26324 确认真实，已恢复为 C6；C3 仍不可定位 | `SURVEY_MANIFEST.json` v3 |
| R3 · 可评集与不可识别台账 | ⏳ 待开 | — |
| 确认单元 | **仍为 0**，任何轮次不得声称确认 | `DATA_INVENTORY.md` §5 |

## 文件

| 文件 | 作用 |
|---|---|
| `RESEARCH_PLAN.md` | **20 轮纲领**：主线三问→轮次、12 问验收表、四道闸门、逐轮失败判据、资源 |
| `MEMO_RECONCILIATION.md` | 外部建议书逐条核对：四项 DOI 身份、哪些主张在生产负结果的代码路径上不成立（附行号） |
| `E17_REPORT.md` | R1 结果：归档可复现；obs-free 的 A/E 中位数为 0.198；全局重标定 1.3%、逐窗缩放 6.7%、事后选臂 8.9%均为事后上界；能量对"修正是否有用"的 AUC 0.261 |
| `PROTOCOL_E17.md` | R1 的预注册协议（判据先于计算） |
| `PREP_REPORT.md` | 准备阶段：连接、环境、资产哈希、5 条口径陷阱、冒烟 |
| `ENVIRONMENT.md` | 主机/端点/解释器/包/磁盘/作业纪律（无凭证） |
| `DATA_INVENTORY.md` | 资产路径与哈希、复用与重建划分、**明知为 0 的五个量** |
| `OBJECTIVE.md` | 本轮目标（已选定 C 并冻结）与未选中的候选 |
| `PROTOCOL.md` | v6 不可静默改动的继承项（骨架，未冻结） |
| `RUNBOOK.md` | 复跑手册与运维陷阱 |
| `literature/LITERATURE_DIGEST.md` | 三条文献线的迁移检验表 + 核实等级 |
| `code/remote/prep_probe.py` | 只读环境探针（产出 `evidence/prep_env.json`） |
| `code/remote/e17_decompose.py` | E17 分解与两条上界（sha256 `a3f0010c…`） |
| `evidence/prep_env.json` | 环境收据（124,726 B） |
| `evidence/prep_smoke.json`、`prep_smoke_run.json` | 冒烟收据 |
| `evidence/e17_report_revised.json` | 服务器修订版（1,544,430 B，sha256 `1219c8f1…`）。初版 `evidence/e17_report.json` 保留。 |

## 写作约束

- 只写准备事实、已核验的资产身份、以及**已执行**的分析结果；未执行的一律标"待开"。
- 所有数字标明出处；跨预算（22/42/82）与跨坐标（E15 原生 vs D2 log1p）一律不并排。
- 凭证不落盘；连接只经 `CELL_SSH_*` 环境变量 + `remote/westc_exec.py`。
- 两个文献子代理曾把笔记写到 `research/`（越界），已移入 `literature/` 并改名；除此之外无越界写入。
