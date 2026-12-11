# LatentWorld 正式 RNA 预训练与时序微调数据集

远端根目录为 `/root/autodl-tmp/lcw_corpora_20261204`。正式静态包纳入 12 项研究，共 **212.30 GB** 源 H5AD，其中训练来源 **202.84 GB**。文件大小按十进制统计，包括原始计数、其他表达层及注释。实际进入模型的细胞数按筛选后的原始行索引统计。正式时序包已通过读取验收。

## 当前构建状态

北京时间 **2026 年 12 月 5 日 10:00**，12 份源文件已全部落盘，正式静态包通过全量索引核对及分划分读取测试。服务器的 `large/static/index.json` 记录 **13,366,898 个细胞、418,684 个群体袋**。[传输回执](receipts/transfer-status.json) · [全量索引](receipts/large-static-index.json)

| 划分 | 研究数 | 细胞数 | 群体袋 |
|---|---:|---:|---:|
| 训练 | 10 | 12,795,355 | 400,775 |
| 验证 | 1 | 325,665 | 10,202 |
| 测试 | 1 | 245,878 | 7,707 |

验收核对了每份源文件的字节数、原始观测行数与索引，并对每项研究抽取 3 个原始细胞复算归一化表达。36 个向量的最大绝对差为 `2.39e-7`。项目读取器分别从训练、验证和测试划分读取了两个真实群体，并通过与正式时序包的基因和数据接口检查。[逐研究验收回执](receipts/large_verification.json) · [读取日志](receipts/final-reading.log)

首次验收发现，下载器将 `b252b015` 的分类观测索引按 HDF5 子项计数，回执误记为 2 行。修正读取逻辑后，按 `codes`、`is_primary_data` 和 RNA 矩阵核对为 927,205 行，重新计算整份文件的 SHA-256 并与下载回执比对一致。修正行数元数据后，验收重跑通过。[下载器实现](fetch_census.py)

## 为什么用 RNA

正式预训练学习当前状态，监督微调学习同一培养的真实状态变化，两者共用 2,048 个有序人类 Ensembl 基因。RNA 在两项有多供体、真实采样间隔的微调研究里均可用。OSCAR 提供同细胞 RNA＋ATAC 配对，但静态配对本身不提供未来终点。项目的四组等预算试验中，只加入同核 ATAC 后，一位造血供体的 D3/D7 RNA 误差由 0.15243/0.21003 改善至 0.14686/0.19330，两项外部药物面板未显示一致优势。本版因此选择 RNA。对于 10x multiome 来源，仅取 RNA 计数。实际间隔来自培养日程，静态库不使用推测的未来或时间标签。[项目消融](receipts/ATAC-ablation.md) · [OSCAR](https://doi.org/10.1093/nar/gkag1033) · [Census 数据层与 primary 定义](https://chanzuckerberg.github.io/cellxgene-census/cellxgene_census_docsite_schema.html)

OSCAR 论文报告 **7,749,898 个同细胞配对、1,136 个样本、138 个数据集、30 种组织**。其下载说明列出了样本与细胞注释、降维坐标及分析结果。作者从原研究汇集 RNA 计数和 ATAC 片段，部分来源需要从 FASTQ 重处理，再按同一细胞条码配对。这里核实了图谱覆盖和原始数据获取路径，统一全库训练矩阵的可获取性仍待验证。当前构建使用已逐项落盘并可读的 RNA 来源。[OSCAR 原文的方法与下载说明](https://doi.org/10.1093/nar/gkag1033)

## Stage 1A 大规模自监督预训练

| 划分 | 研究来源 |
|---|---|
| 训练，10 项 | Tabula Sapiens、SEA-AD 前额叶、人胚胎发育、Asian Immune Diversity Atlas、成人狼疮 PBMC、免疫衰老、MSK SPECTRUM、成人视网膜、人乳腺图谱、胎儿大脑区域与皮层 |
| 验证，1 项 | 早孕滋养层图谱的体内样本 |
| 测试，1 项 | 人胰岛图谱 |

验证研究可追溯至 Human Cell Atlas 项目 `aecfd908-674c-4d4e-b36e-0c1ceab02245`，使用其中体内样本的 RNA。测试研究的作者从 IIDP 获得 48 位供体的胰岛并完成测序，另明确说明该队列独立于 HPAP。两项来源都按整项 collection 留出。公开资料能核对研究与招募来源，跨匿名图谱的个人级身份重叠仍有不确定性。[滋养层项目与来源编号](https://explore.data.humancellatlas.org/projects/aecfd908-674c-4d4e-b36e-0c1ceab02245) · [胰岛原始研究](https://doi.org/10.1038/s44318-026-00744-w)

1. **固定来源。** Tabula 复用已在服务器上的 Discover 版本 `1c88f927-bcbb-4bb1-9881-281842945a2d`，45,013,733,785 字节。其他 11 项固定到 Census `2025-11-08` 归档。每个 collection 取一个对象，保存发行版、数据集 UUID、文件大小、ETag 与研究归属。对各研究的使用和引用沿原记录。[研究与资产清单](candidate-static-assets.json) · [实际路径与划分](receipts/large-sources.json)
2. **筛选细胞和基因。** 按元数据保留 primary、指定 RNA assay、供体已标识且计数非空的细胞。袋内细胞共享供体、组织、平台和可用样本标识。训练侧 Tabula 细胞确定统一的 2,048 基因顺序。归一化以各细胞全人类 RNA 文库为分母，取 `log1p(CP10k)` 后读取实际测得的面板基因；没有测量的坐标带 mask。模型能在不同筛选策略下重读完整的来源矩阵。[基因词表选择代码](static/genes.py) · [群体索引](static/build_index.py)
3. **存储。** 远端 `atlas/` 存放新增原始 H5AD，原有 Tabula 单独按固定路径引用。`large/static/` 索引提供每袋原始行、出处与可见基因。读取器按批次投影 RNA，避免在磁盘上重复展开整个人类基因矩阵。文件下载支持固定范围和 ETag 断点续传，逐块回读后保存全文件 SHA-256。multipart ETag 仅用于验证下载对象版本。
4. **留出与验收。** 正式静态验证和测试按整项研究留出。Jerber 与 Cuomo 均独立于所选静态 collection。跨研究无共同受试者身份编码时，能够核实到研究来源和已公开供体标签；无法全面排除匿名受试者在不同图谱中复现。`finalize_large.py` 等待目标原件全数到位，核对来源字节数、每个研究的抽样表达和静态到时序的 schema，再写入总回执。[完整包验收入口](static/finalize_large.py)

正式静态来源已经完成文件结构预检。对 11 份固定 Census H5AD 做受限的 HTTP Range 读取，均实际读到了 CSR 编码的 `raw/X`、primary 标记与供体分类。已完整落盘的早孕滋养层验证研究包括 **34 位供体、325,665 个细胞、10,202 个群体袋**。能映射的面板基因有 2,046 个。三个 assay 各抽两行，索引读取与原始计数独立复算的最大绝对误差低于 `2.39e-7`。这项结构预检与整文件验收分别记录。[11 份来源的预检回执](receipts/h5ad_preflight.json) · [验证研究的表达复算](receipts/validation-study-check.json)

胰岛外测索引保留 **48 位供体、245,878 个细胞、7,707 个群体袋**，可映射 2,040 个面板基因。其余 8 个基因在该项研究中使用观测掩码。[测试研究索引与平台计数](receipts/test-study-index.json)

小套的 Tabula 验证供体 TSP4 和测试供体 TSP5 均进入正式静态训练。已有试验使用的 Tabula 供体留出分数也只适用于各自的旧划分。正式编码器的泛化应在整项留出的滋养层和胰岛研究上评价。

## Stage 1B 真实时序监督微调

| 时序来源 | 训练轨迹 | 验证轨迹 | 测试轨迹 | 时间与可观测面板 |
|---|---:|---:|---:|---|
| Cuomo 人 iPSC 内胚层分化 | 48 | 12 | 18 | D0–D3 的连续三至四个采样日，1,649 个基因 |
| Jerber 人 iPSC 神经分化 | 59 | 35 | 25 | D11→D30→D52，1,946 个基因 |

正式包共有 **197 条轨迹、460 条相邻转移、35,602 个实测细胞**。训练、验证、测试分别覆盖 86、47、42 位统一映射后的供体。先按整项培养或培养池划分，再剔除跨角色共享的 HipSci 供体；两项研究的供体标识在划分前先映射至同一编码。每群体最多抽取 64 个真实细胞。各时点分别收样，监督目标是该培养的后续群体 RNA。该包适用于基础转移和开环续推，药物选择需另配带处理对照及第二动作分支的监督。[时序构建与划分](temporal/build_temporal.py) · [逐组回执](receipts/large_temporal.json) · [Cuomo 数据](https://zenodo.org/records/3625024) · [Jerber 原文](https://doi.org/10.1038/s41588-021-00801-6)

远端数据为 `large/temporal/edges.npz`，来源映射为 `large/temporal/cell_manifest.tsv.gz`。独立复核回到原始 counts 重算每个研究、每个划分的抽样向量，最大绝对误差 `2.71e-7`，并检查了培养、供体和实验板的划分。[真实表达复算](receipts/temporal_verification.json)

**对微调规模的判断。** 训练侧的 107 条供体轨迹来自 17 场培养或培养池，提供 252 条相邻转移。测试侧有 5 场培养或培养池、43 条轨迹、104 条相邻转移。适合先冻结 RNA 表征，训练基础转移，并检验预测中态对下一步的增量。以培养为单位报告误差，可避免把共享培养环境的多条供体轨迹当作独立重复。200 GB 以上静态 RNA 带来的收益仍需用相同时序划分、不同预训练规模的模型直接比较。

## 数据入口

```bash
D=/root/autodl-tmp/lcw_corpora_20261204
CODE="$D/worktree-core"
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
# 完整静态包的留出分组、原始表达抽查和兼容性回执
"$PY" "$D/scripts/finalize_large.py" "$D" --code "$CODE"
# 从各静态划分加载两个实际群体，不拟合模型
"$PY" "$D/scripts/indexed_training.py" "$D/large/static" --code "$CODE"
"$PY" "$CODE/main.py" audit --kind endpoint --data "$D/large/temporal/edges.npz"
```

正式训练时，可在索引读取命令上指定 `--device cuda --steps N --output representation.pt` 调用项目的预训练器，随后用 `fit-transition --data "$D/large/temporal/edges.npz" --parent representation.pt --out transition.pt` 做监督微调。两步各自的训练指标应在相应留出集上报告。本次交付目标为数据构建。

服务器的 `worktree-core/` 保存构建时本地工作区的 35 个 Python 文件。该副本已按 SHA-256 逐文件核对，并通过小套静态数据和正式时序数据的 CLI 审计。[代码指纹](receipts/worktree-core.json)

交付验收时，数据分区剩余 **24.31 GB**。正式静态读取器直接读取源 H5AD 和索引。可复用清单包含固定基因顺序、正式静态来源路径与文件版本、以及两项时序原件的路径和 SHA-256。[基因清单](receipts/genes.tsv) · [正式静态来源](receipts/large-sources.json) · [时序原件清单](receipts/temporal_sources.json)
