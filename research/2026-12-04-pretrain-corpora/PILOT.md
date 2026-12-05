# LatentWorld 小规模预训练与时序微调数据集

2026 年 12 月 4 日。两部分均已在授权服务器建成并经模型数据读取器核验。运行两阶段训练所需的数据、来源索引与轨迹记录合计 **570,653,067 字节，约 0.571 GB**。`pilot/static/` 可单独读取，训练时无需为小套打开 45 GB 的原始图谱。远端根目录为 `/root/autodl-tmp/lcw_corpora_20261204`。

| 用途 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| Stage 1A 自监督，Tabula Sapiens | 66,290 个细胞，19 位供体 | 1,024 个细胞，供体 TSP4 | 512 个细胞，供体 TSP5 |
| Stage 1B 监督，Cuomo 内胚层分化 | 12 条轨迹 | 4 条 | 4 条 |
| Stage 1B 监督，Jerber 神经分化 | 12 条轨迹 | 4 条 | 4 条 |

**模态选择。** 两阶段输入均为人类 RNA，部署只需测得的起点 RNA 和实验日程。已有四组等预算比较中，同核 ATAC 改善了一个留出造血供体的未来 RNA 读出，但两项外部药物面板收益不一致。用同一 RNA 输入做小规模消融，能分别归因于预训练目标和时序监督。静态细胞无需补造潜时间标签。[已有模态消融](receipts/ATAC-ablation.md) · [OSCAR 配对图谱](https://doi.org/10.1093/nar/gkag1033)

**静态数据。** 复用 Tabula Sapiens 的固定 Discover 版本 `1c88f927-bcbb-4bb1-9881-281842945a2d`。筛选 primary、10x、供体已知且计数非空的细胞，按供体、样本、组织和 assay 分组，每组最多抽取 256 个细胞，每袋最多 32 个。基因词表由另外 13 位训练供体的 16,442 个细胞确定。筛选具有唯一符号的蛋白编码 Ensembl 基因，在训练细胞中检出率至少 2%，按归一化表达方差保留 2,048 个。对每个细胞先用全人类 RNA 计数求文库大小，再计算 `log1p(10000 × count / library_size)`。额外排除了历史留出供体 TSP1、TSP10。正式预训练的整项留出研究完全独立于小套。[原始研究](https://doi.org/10.1126/science.abl4896) · [固定 H5AD 版本](https://datasets.cellxgene.cziscience.com/1c88f927-bcbb-4bb1-9881-281842945a2d.h5ad)

**时序数据。** 在正式微调的训练部分内重新按整场培养和跨研究统一的 HipSci 供体划分。每个群体最多取 8 个实测细胞，40 条轨迹合计 99 条相邻转移、1,112 个实际细胞。Cuomo 的相邻间隔为 24 小时，Jerber 为 456 和 528 小时。每条边连接同培养、同细胞系的前后两个群体快照。Jerber 可映射 1,946 个面板基因，Cuomo 可映射 1,649 个，其余由观测掩码标明。每条轨迹随包提供源细胞、采样日和板号或文库标识。[Cuomo 作者计数与元数据](https://zenodo.org/records/3625024) · [Jerber 原始研究](https://doi.org/10.1038/s41588-021-00801-6)

**用途和检查。** 小套适合通路检查、比较掩码重建和学生–教师目标，以及检查预训练表示能否迁移到实测未来。静态验证与测试各只有一位供体。小套时序测试也属于正式训练侧，正式性能应另报。静态 15 个原始细胞向量的独立计算最大绝对误差为 `2.39e-7`。两套时序数据共核对 24 个向量，最大误差为 `2.71e-7`。原生 `Archive`、`batch` 和静态到时序的 `audit_transfer` 均通过。[小套复核](receipts/pilot_verification.json) · [时序复核](receipts/temporal_verification.json)

在服务器读取数据可执行以下命令。`CODE` 是本次用于验收的代码副本，`PY` 是已安装所需依赖的解释器。

```bash
D=/root/autodl-tmp/lcw_corpora_20261204
CODE="$D/worktree-core"
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
"$PY" "$CODE/main.py" audit --kind static --data "$D/pilot/static"
"$PY" "$CODE/main.py" audit --kind endpoint --data "$D/pilot/temporal/edges.npz"
```

预训练入口为 `pretrain --data "$D/pilot/static"`，随后 `fit-transition` 读取 `"$D/pilot/temporal/edges.npz"` 和预训练生成的 `--parent` 检查点。数据包另附构建代码与原始行索引，便于重建抽样。

服务器的 `worktree-core/` 保存构建时本地工作区的 35 个 Python 文件。该副本已按 SHA-256 逐文件核对，并通过小套静态数据和正式时序数据的 CLI 审计。[代码指纹](receipts/worktree-core.json)

小套与正式包共用同一份有序基因清单。小套静态来源可按固定版本重建，时序原件另有 SHA-256。远端 `pilot/temporal/cell_manifest.tsv.gz` 记录每个入选细胞的原始来源及分组。[基因清单](receipts/genes.tsv) · [小套静态来源](receipts/pilot-sources.json) · [时序原件清单](receipts/temporal_sources.json)
