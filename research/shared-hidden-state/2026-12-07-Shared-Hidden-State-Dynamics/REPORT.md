# 共享隐状态动力学研究总览

在同一冻结自然划分下，各阶段依次检验状态依赖、中态读出、响应监督、共享转移和观测更新。后续实验沿用 H1 的 `FAIL` 判定。独立确认单元为 0。[冻结划分](v1/evidence/split_manifest.json) · [冻结门槛](v1/evidence/frozen_config.json) · [读数差异与服务器核验](v6/SERVER_RECONCILIATION.md)

| 阶段 | 研究问题和记录 |
| --- | --- |
| LW-MCLT-001 | [状态依赖门槛、错换对照与自然时序基线](v1/REPORT.md) · [复跑](v1/RUNBOOK.md) |
| LW-STATE-002 / 003 | [状态可辨识性](../2026-12-07-Predictive-State-Identifiability/REPORT.md) · [起点重建误差与抽样噪声](../2026-12-07-State-Root-Cause/REPORT.md) |
| LW-STATE-004 | [实测与预测中态的独立读出和十二问验收](v2/EXPERIMENT_REPORT.md) · [复跑](v2/EXPERIMENT_RUNBOOK.md) |
| LW-STATE-005 | [同袋、异袋以及估计器对照](v3/EXPERIMENT_REPORT.md) · [复跑](v3/EXPERIMENT_RUNBOOK.md) |
| LW-STATE-006 | [辅助响应监督与共享算子](v4/EXPERIMENT_REPORT.md) · [时序复跑](v4/EXPERIMENT_RUNBOOK.md) · [数据准入复跑](../FROZEN-REFERENCES.md#数据准入复跑) |
| LW-STATE-007 | [预训练、D1 迁移、共享转移和观测更新实验报告（Word）](v5/LW-STATE-007_实验报告.docx) · [复跑](v5/EXPERIMENT_RUNBOOK.md) |
| LW-STATE-008 | [后续研究状态](v6/README.md) · [能量和对齐分解](v6/E17_REPORT.md) · [能量闸门](v6/R2_REPORT.md) · [冻结状态形状](v6/E01_REPORT.md) · [群体偏移](v6/E04_REPORT.md) |

[冻结资料引用定位](../FROZEN-REFERENCES.md)提供历史原文中指向同项目其他研究与源码的现位置。
