# 冻结资料引用与本地复跑

下表按原文件和引用名称定位已经迁移的项目内资料。表内链接指向当前可读取的位置。原文保留发布时或迁移前已记录的相对路径，源文件和发布校验清单可在各阶段目录核对。

| 原文位置 | 现行目标 |
| --- | --- |
| [v2/EXPERIMENT_REPORT.md](2026-12-07-Shared-Hidden-State-Dynamics/v2/EXPERIMENT_REPORT.md) | [生成接口](../../src/world/model.py#L155) · [已有路线实验](../multistep-intervention/2026-12-03-cv-branch30/REPORT.md) · [CHLA-9](../release-and-validation/2026-12-04-stage2-release/EVIDENCE.md) · [A375 审计](../state-prediction/2026-12-01-predictive-state/sequence-audit/REPORT.md) |
| [v3/ARCHITECTURE.md](2026-12-07-Shared-Hidden-State-Dynamics/v3/ARCHITECTURE.md) | [主干](../../src/world/model.py#L66) · [状态转移](../../src/world/transition.py#L363) · [编码器](../../src/world/encoder.py#L48) · [损失](../../src/world/objectives.py#L102) · [校准](../../src/world/trajectory.py#L125) · [终点生成](../../src/tasks/rna_prediction.py#L113) |
| [v3/DATA_AUDIT.md](2026-12-07-Shared-Hidden-State-Dynamics/v3/DATA_AUDIT.md) | [已暴露的设计](../second-action-decisions/2026-12-04-second-core/population/clonal/design.json) · [历史评估](../second-action-decisions/2026-12-04-second-core/population/clonal/REPORT.md) · [前期 hM_d4 核查](../historical-versions/v5/2026-12-03-report10/history/REPORT.md) · [WM989 与 A375](../state-prediction/2026-12-01-predictive-state/sequence-audit/REPORT.md) · [CHLA-9 与 Busch](../release-and-validation/2026-12-04-stage2-release/EVIDENCE.md) · [CellTag](../state-prediction/2026-12-03-origin-information50/REPORT.md) · [项目预训练候选目录](../world-model-core/2026-12-04-pretrain-corpora/candidate-static-assets.json) |
| [v4/ARCHITECTURE.md](2026-12-07-Shared-Hidden-State-Dynamics/v4/ARCHITECTURE.md) | [原生状态接口](../../src/world/model.py#L66) |
| [v4/DATA_AUDIT.md](2026-12-07-Shared-Hidden-State-Dynamics/v4/DATA_AUDIT.md) | 本地 H5AD（已移至服务器 `/root/autodl-tmp/datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad`） · [历史投影回执](../second-action-decisions/2026-12-04-second-core/drug-scaffold/sci-wells-2048.json) · [既有参考连接代码](../second-action-decisions/2026-12-04-second-core/drug-scaffold/project_wells.py) · [同源历史评估](../midpoint-state/2026-12-03-midstate150/benchmark/PROTOCOL.md) · [本地基因表](../world-model-core/2026-12-04-pretrain-corpora/receipts/genes.tsv) · [历史缓存指纹](../second-action-decisions/2026-12-04-second-core/decision-time/pdac/join.json) · [向正式面板的投影记录](../second-action-decisions/2026-12-04-second-core/drug-scaffold/REPORT.md) · [归档清单](../world-model-core/2026-12-02-core-integration/production/sources.json) · [本地自然边](../world-model-core/2026-12-02-core-integration/production/inputs/edges.npz) · [历史克隆评价](../second-action-decisions/2026-12-04-second-core/population/clonal/REPORT.md) · [历史 CellTag 样本连接](../state-prediction/2026-12-03-origin-information50/REPORT.md) · [历史静态资产](../world-model-core/2026-12-04-pretrain-corpora/candidate-static-assets.json) · [本地均值归档](../state-prediction/2026-12-01-server-rollout/evidence/mixseq-expt10.npz) · [历史提取回执](../state-prediction/2026-12-01-server-rollout/evidence/mixseq-receipt.json) · [历史协议](../state-prediction/2026-12-01-server-rollout/screen/REPORT.md) · [既有资产核验](../../docs/REMOTE_DATASETS_2026-12-07.md) · 本地数据目录（已移至服务器 `/root/autodl-tmp/datatset/`） · [项目资产表](../../DATASETS.md) · [作者记录及历史协议](../midpoint-state/2026-12-03-midstate150/benchmark/PROTOCOL.md) |
| [v4/DATA_CONTRACT.md](2026-12-07-Shared-Hidden-State-Dynamics/v4/DATA_CONTRACT.md) | [基因表](../world-model-core/2026-12-04-pretrain-corpora/receipts/genes.tsv) |
| [v4/LITERATURE.md](2026-12-07-Shared-Hidden-State-Dynamics/v4/LITERATURE.md) | [原生转移实现](../../src/world/transition.py#L139) · [原生状态接口](../../src/world/model.py#L66) · [原生接口](../../src/world/model.py#L82) |
| [v4/WAVE_CODE_AUDIT.md](2026-12-07-Shared-Hidden-State-Dynamics/v4/WAVE_CODE_AUDIT.md) | [近期共享状态原生接口](../../src/world/model.py) |

第六阶段文献登记表中的项目路径可从这三份本地笔记定位。[隐状态笔记](2026-12-07-Shared-Hidden-State-Dynamics/v6/literature/lit_A_state_2026-12-08.md) · [动力学笔记](2026-12-07-Shared-Hidden-State-Dynamics/v6/literature/lit_B_dynamics_2026-12-08.md) · [文献摘要](2026-12-07-Shared-Hidden-State-Dynamics/v6/literature/LITERATURE_DIGEST.md)

## 冻结版本与迁移前版本

以下三份 Markdown 在迁移前已与发布清单上的版本不同。阶段目录保留迁移前的文件。与发布清单逐字节一致的版本来自两个隔离工作树，复核包按阶段和原名保存三个文件。[原版恢复包](../../.codex/organization-research/shared-hidden-state-original-markdown.zip)

| 阶段文件 | 发布版本 SHA-256 | 隔离工作树 |
| --- | --- | --- |
| [v3/DATA_AUDIT.md](2026-12-07-Shared-Hidden-State-Dynamics/v3/DATA_AUDIT.md) | `67592c73f14b5593fd582a398b1c7ff96d6063ec68774f0ca3e743e09bc9ea49` | `lw-state-005-worktree/projects/LatentCellWorld/research/2026-12-07-Shared-Hidden-State-Dynamics/v3/DATA_AUDIT.md` |
| [v3/LITERATURE.md](2026-12-07-Shared-Hidden-State-Dynamics/v3/LITERATURE.md) | `e1b8ffe530ce9fb53093f1b5f68e600baf2bf3b78792917642c1b72dc3e89b94` | `lw-state-005-worktree/projects/LatentCellWorld/research/2026-12-07-Shared-Hidden-State-Dynamics/v3/LITERATURE.md` |
| [v4/DATA_AUDIT.md](2026-12-07-Shared-Hidden-State-Dynamics/v4/DATA_AUDIT.md) | `904fc2d352765b93b8378c4494ca98d27a6639b362e6903e2457ab88504aa33c` | `lw-state-006-worktree/projects/LatentCellWorld/research/2026-12-07-Shared-Hidden-State-Dynamics/v4/DATA_AUDIT.md` |

下载收据的 `output` 字段记录当时的绝对路径。五个 `.gz` 文件及各自收据一起位于 [第七阶段下载目录](2026-12-07-Shared-Hidden-State-Dynamics/v5/evidence/local-transfer/)。第六阶段记载的 `survey` 回执是当时的流程状态。[分支协议 §6](2026-12-07-Shared-Hidden-State-Dynamics/v6/PROTOCOL_BRANCH.md#6-环境限制sop-阶段回执停在-survey已接受)

## 数据准入复跑

从项目根目录运行以下 PowerShell 命令，在指定的临时目录输出四份准入表。[复跑入口](2026-12-07-Shared-Hidden-State-Dynamics/v4/replay_metadata.py) · [冻结实现](2026-12-07-Shared-Hidden-State-Dynamics/v4/audit_metadata.py) · [数据准入报告](2026-12-07-Shared-Hidden-State-Dynamics/v4/DATA_AUDIT.md)

```powershell
$replayDir = Join-Path ([IO.Path]::GetTempPath()) ('lw-state-006-' + [guid]::NewGuid().ToString('N'))
python -B research/shared-hidden-state/2026-12-07-Shared-Hidden-State-Dynamics/v4/replay_metadata.py datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad $replayDir
```

生成端用显式 H5AD 路径读取输入。四份结果中的来源字段沿用发布时的路径写法，便于逐项校验。输出目录含 5,761 条准入记录和 2,468 条条件支持记录。[发布校验清单](2026-12-07-Shared-Hidden-State-Dynamics/v4/evidence.sha256)
