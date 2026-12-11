# LW-MCLT-001 源码与数据准入

主代码固定为 LatentWorld `3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f`，独立检出于运行目录的 `upstream/`。用于比照的 research 分支提交为 `9d2f385ee1cfd0d2c6967d2cd887e9e12c693c38`。实验脚本单独存于 `code/remote/`。

| 固定源码位置 | 核对结果与用途 |
|---|---|
| `src/world/model.py:49`、`:75`、`:134` | 初始状态冻结源 RNA 编码。自然 `step()` 推进粒子均值与绝对时钟。端点条件使用额外的动作记忆。 |
| `src/world/trajectory.py:96`、`:125`、`:258` | 自然训练入口读取原生 endpoint 归档。仅 `drift_*` 和 `protocol_weights` 解冻，已有损失监督潜在均值和 RNA 均值。 |
| `src/world/objectives.py:28`、`:102` | 表征阶段使用掩码重建、完整重建和现有正则。端点条件 Flow 的目标粒子由冻结编码器产生。 |
| `src/tasks/rna_prediction.py:56` | 原生生成器使用积分步、残差和均值约束。生成积分时间和真实采样时长有各自的接口。 |
| `src/tasks/rna_trajectory_evaluation.py:525` | 内置评估先准备起点与协议，再对测量目标评分。原生输出按其自身口径报告。 |

## 物理身份与历史暴露

正式时序档案的两个 SHA-256 与构建回执一致。用 `cell_manifest.tsv.gz` 中的物理文库或板连接细胞、供体、培养和轨迹，HipSci 供体跨研究合并。460 条边形成 12 个身份连通分量，分别在训练、开发和历史外评中分布为 3、5、4 个，没有跨角色冲突。按角色保留 252、104、104 条边。

`Cuomo/expt_28`、`Cuomo/expt_41`、`Cuomo/expt_44`、`Jerber/pool1`、`Jerber/pool4` 的 43 条轨迹已经多次参与历史评估。本轮沿用 `historical_dev` 登记。对 scNODE 的 Schiebinger 子集按 Waddington-OT 同源处理，历史研究已开启其中多个时点。cHSPCTrack 本地文件是 metacell，Biddy、LARRY 和 Sanger 现存输入也有项目历史评估或物理身份缺口。本轮未验证到合格的新独立确认组。 [历史测试组](../../v6/LatentWorld_v5_independent_review.md) · [同一云与轨迹复用检查](../../v6/shared-transition-three/run.py)

## 表征与动作资料

历史 R2 检查点体系包括 1,024 基因的旧 RNA/配对权重、512 基因的 Tabula 权重及 64 基因的扩缩容检查点。它们与当前冻结的 2,048 基因轴不同。R3 采用本地已有静态语料，在训练研究中分层抽样，验证只读取已指定的滋养层研究。

CHLA-9 历史资料缺逐谱系真实时长，且中态读出误差高于起点岭回归和共同响应。A375 为编号重复匹配，缺可核实的共同分培养谱系。sci-Plex3 的标签和同期对照不足以建立真实多段培养身份。WM989 支持探索性的条码 RNA 回放，每条路线仅一库、不同路线共用克隆，历史冻结预测在五条路径上均逊于共同响应。这些材料未满足本轮独立 F2 的准入。 [CHLA-9](../../../release-and-validation/2026-12-04-stage2-release/EVIDENCE.md) · [A375](../../../state-prediction/2026-12-01-predictive-state/sequence-audit/REPORT.md) · [WM989](../../../multistep-intervention/2026-12-03-cv-branch30/REPORT.md)
