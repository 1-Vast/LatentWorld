# 共享隐状态转移研究包（v6）

本目录是 2026-12-06 的 v6 研究包：在正式 Cuomo、Jerber 自然分化 RNA 的固定划分上，研究「同一个隐状态在预测、生成、实测更新和后续动作预测中是否具有稳定可检验含义」，并给出下一轮研究路线。它直接承接并支持 2026-12-07 的[共享隐状态动力学](../README.md)研究。

## 路线与审查文档

- [以共享隐状态转移为核心的研究路线与数学审查](LatentWorld_shared_transition_research.md)：文献调研、代码与预测归档复核、数学推导和下一轮实验设计；本文没有训练新的生物预测模型。
- [v5 条件群体流独立复核](LatentWorld_v5_independent_review.md)：对 v5 条件群体流（[现行位置](../../historical-versions/v5/conditional-population-flow/REPORT.md)）的独立审查，结论是完整细胞云未提供稳定的额外终点收益，下一步优先研究中态可替换性。

## 子研究

- [共享群体转移三轮诊断](shared-transition-three/REPORT.md)：43 条留出轨迹、5 个培养组，检查中态与历史各有多少信息、共享转移是否可辨识。[协议](shared-transition-three/PROTOCOL.md) · [结果](shared-transition-three/artifacts/results.json) · [复跑脚本](shared-transition-three/run.py)
- [实测中态何时能改善下一步预测](midpoint-restart/REPORT.md)：同一第二步模型分别更换中态均值与协方差，在 Cuomo、Jerber 上比较四种矩组合。[协议](midpoint-restart/PROTOCOL.md) · [结果](midpoint-restart/results.json) · [复跑脚本](midpoint-restart/run.py)

## 复跑

`study.py`、`run.py`、`audit_archive.py` 为上一轮共享转移训练与审计入口；两个子研究的复跑入口见各自目录。数据与权重沿用 v5 授权服务器上的正式划分与冻结权重。

维护说明：本目录原有一份 `PROTOCOL(1).md` 与 `midpoint-restart/PROTOCOL.md` 内容相同，是下载副本；清理时按同哈希去重，保留 `midpoint-restart/PROTOCOL.md`，删除清单与恢复方式记录在整理回执中。
