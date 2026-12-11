# Phase IV-R2 数据准入

核验日期为 2026 年 11 月 30 日。证据来自本地原始文件，按文件读取细胞轴、特征轴和分组字段。HDF5 表达值检查限定于每个矩阵存储顺序的前 65,536 个值，Cuomo 表达值检查限定于每个 CSV 的前三个特征行。数据文件未写入。完整结果、实际分组键与复现入口见 [data_audit.json](/D:/cell/projects/LatentCellWorld/research/phase4_r2/manifests/data_audit.json) 和 [audit_data.py](/D:/cell/projects/LatentCellWorld/research/phase4_r2/scripts/audit_data.py)。

| 数据 | 准入范围 | 证据限制 |
|---|---|---|
| Tabula Sapiens 2.0 | 静态 RNA 预训练和供体留出重建，可使用核验通过的 `raw/X` 子集 | 整体表达载荷仅做抽样。供体和样本标签可用，物理样本关系仍以采样文档为准 |
| Cuomo 2020 | 自然时间阶段的群体预测，按供体隔离，使用同一 `donor × experiment` 的来源和终点群体 | 两份细胞轴精确一致，完整特征轴和压缩载荷完整性待读。抽样否定整型计数假设 |
| Jerber 2021 | 自然时间阶段群体预测，分量、供体、培养池留出各有明确边界 | 严格分量数为 3，实际有跨阶段证据的分量为 2，且区域规模悬殊 |
| SpatialCorpus Xenium | 已确认物理切片上的静态图与空间统计 | 脑数据可追溯至三个切片。其余四个本地文件的 `library_key` 仅为 `section`，物理切片边界与坐标单位仍需逐文件核验 |
| Xenium Human Brain | 原始空间矩阵与坐标接口验证 | 与 SpatialCorpus 的健康脑数据为同一批细胞，评估时合为一个独立性单位 |
| Parse 10K 和 100K | 文件与样本元数据审计 | 两个子集存在逐细胞交集，未读取表达数值 |
| cHSPCTrack | 可描述汇总时间与 metacell 结构 | 现有字段缺少克隆或单细胞谱系对应 |
| BMMC CITE-seq | 压缩资产识别 | 解压流的 HDF5 签名匹配。RNA 与蛋白的逐细胞配对待核验 |

## Tabula Sapiens 2.0

`X` 与 `raw/X` 都是 `1,136,218 × 60,606` 的 CSR 矩阵。全体细胞的 `is_primary_data` 都为真。共 24 个供体、658 个样本标签、75 个组织标签和 46 个 `_scvi_batch` 标签。658 个 `donor × sample` 组合对应 658 个样本标签，样本标签在供体之间的交集为零。最小供体有 461 个细胞，最大供体有 213,530 个细胞，按细胞汇总的结果容易由大供体主导。

| Assay | 细胞数 |
|---|---:|
| 10x 3′ v3 | 1,025,717 |
| 10x 5′ v2 | 67,331 |
| Smart-seq2 | 41,501 |
| Smart-seq3 | 1,669 |

`X` 与 `raw/X` 的 feature 索引逐位一致。60,606 个 Ensembl ID 以 `ENSG` 开头且无重复。两个矩阵抽样值均为有限、非负，`X` 抽样全为非整型值，`raw/X` 抽样全为整型值，底层存储均为 float32。正式拟合时，对选中行再验证 `raw/X` 的有限性、非负性和整数语义。实测空间面板或跨 assay 合并时，缺席的 feature 应保留评价掩码。`.obsm` 的既有 PCA、UMAP、scVI 表征与 `var` 的全表表达统计可能已看过评价细胞。PCA、归一化统计量、HVG、程序覆盖筛选或表达特征选择应在训练集拟合。

## Cuomo 2020

元数据 93 列表头前缺一个行索引名，实际 36,044 条记录均为 94 列。对字段位置统一偏移一列后，首列索引、`cell_name`、原始 CSV 列名与 `log_normalised_counts` CSV 列名四条细胞轴精确逐位一致。四条轴各有 36,044 个唯一 ID。ID 集合差、重复与位置差均为零。两个 CSV 的前三个特征 ID 一致，共各检查 108,132 个数值，每份均有 100,917 个非整型值。`raw_counts` 只能作为压缩档案名称记录，整型 UMI 计数模型需要另有已核验的计数层。

| 阶段 | 细胞数 |
|---|---:|
| day0 | 9,661 |
| day1 | 9,443 |
| day2 | 8,455 |
| day3 | 8,485 |

125 个供体和 28 个实验标签形成 160 个实际 `donor × experiment` 组合。下表仅要求两端阶段存在，任何最低细胞数门槛还需用实际组大小核验。配对单位为同一背景下分别采样的两个群体。

| 阶段组合 | 供体有两阶段 | 同一供体和 experiment 有两阶段 | 同一供体和 experiment 缺阶段 |
|---|---:|---:|---:|
| day0 → day1 | 103 | 120 | 40 |
| day0 → day2 | 96 | 104 | 56 |
| day0 → day3 | 96 | 109 | 51 |
| day1 → day2 | 91 | 100 | 60 |
| day1 → day3 | 98 | 116 | 44 |
| day2 → day3 | 96 | 105 | 55 |

## Jerber 2021

旧式 HDF5 CSR 数据为 `205,416 × 32,738`，细胞索引与特征名各自唯一。`sample_id` 和 `sample_index` 各有 151 个标签，培养池有效标签 17 个。表达层抽样全为非整型值，`var` 识别为特征名轴，跨数据集合并需独立的唯一 ID 映射。自然阶段比较采用 `treatment=NONE` 的 `donor × pool` 群体，依编码字段解析后进行同组阶段匹配。完整图使用 213 个供体与 17 个培养池间观察到的 250 条边。

| 分量 | 供体 | 池 | 样本 | 总细胞 | 分阶段细胞 D11 / D30 / D52 | NONE 跨阶段组 D11→D30 / D11→D52 / D30→D52 |
|---|---:|---:|---:|---:|---|---|
| pool1 | 7 | 1 | 11 | 17,026 | 3,604 / 1,862 / 11,560 | 7 / 7 / 7 |
| 主要分量 | 199 | 15 | 138 | 188,169 | 47,057 / 48,307 / 92,805 | 174 / 173 / 173 |
| pool14 | 7 | 1 | 2 | 221 | 0 / 0 / 221 | 0 / 0 / 0 |

三种切分在机器审计中保存了检验组和实体交集。供体和池的单轴切分采用按字典序排序后轮流分配的固定三折，未做表达驱动分配。拟合前应将实际采用的输入筛选和折号与冻结清单关联。

| 留出轴 | 跨训练和测试供体 | 跨训练和测试培养池 | 跨训练和测试样本 | 解释 |
|---|---|---|---|---|
| donor–pool 连通分量 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | pool14 缺少任何阶段对。主要分量留出时，其余可配对训练群体仅来自 pool1 |
| donor | 0 / 0 / 0 | 17 / 17 / 17 | 151 / 151 / 151 | 对共享培养池和物理样本背景下的新供体做诊断 |
| pool | 22 / 22 / 20 | 0 / 0 / 0 | 0 / 0 / 0 | 对可能共享供体背景的新培养池做诊断 |

## 空间身份、切片与面板

五份 SpatialCorpus 文件的 `obsm` 均为空。所有行的 `obs.x/y`、`obs.x_centroid/y_centroid` 都有限且逐位相等。逐文件观测到的组织为结肠、脑、肾、淋巴结和胰腺。五份文件间有 4–27 条裸 barcode 重合，每对文件的 `donor_id × library_key × barcode` 复合身份交集为零。裸 barcode 的跨文件交集不足以识别重复样本。

| SpatialCorpus 数据 | 细胞 × 特征 | 与供应商原始健康脑面板的基因 ID 交集 |
|---|---:|---:|
| 结肠 | 270,984 × 325 | 31 |
| 脑 | 110,248 × 264 | 264 |
| 肾 | 97,560 × 377 | 54 |
| 淋巴结 | 377,985 × 377 | 54 |
| 胰腺 | 103,901 × 377 | 54 |

原始脑矩阵记录 24,406 个唯一 barcode，和 `cells.csv.gz` 精确逐位相同。541 个原始特征项中有 319 个 Gene Expression、20 个 Negative Control Probe、41 个 Negative Control Codeword 和 161 个 Unassigned Codeword。原始细胞与 SpatialCorpus 脑文件 `healthy` 组按 barcode 精确一一匹配，24,406 个细胞质心的两个坐标轴各在 0.001 µm 以内相符。10x 公开页面将健康、胶质母细胞瘤、阿尔茨海默病对应至三个脑切片，报告的细胞数分别为 24,406、40,887、44,955，与本地 `library_key` 一致。健康与胶质母细胞瘤切片位于同一载玻片。切片与供体、状况完全共线，无法从该脑集合单独识别其各自的影响。坐标的 µm 单位可直接验证于原始健康脑和本地对应的 SpatialCorpus 健康脑。 [10x Genomics 脑数据](https://www.10xgenomics.com/jp/datasets/xenium-human-brain-preview-data-1-standard) · [10x Genomics Xenium 输出说明](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs)

脑切片之间不构边。其余组织中，`library_key=section` 和 org/tissue 字段尚不足以证明物理切片边界。面板的基因集合差异需要掩码保留，未测量基因不能编码为实测零。目录中有部分下载的 Xenium 输出总包 `.zip.part`。本次身份核验使用分别下载的细胞矩阵和坐标文件。

## 其他资产

Parse 10K 和 100K 分别为 `10,000 × 40,352` 和 `100,000 × 40,352` 的 CSR 文件。10K 的所有 10,000 个细胞索引均出现在 100K，两个文件共享全部 12 个供体、24 个样本和 24 个供体–样本组合。两份文件只有一个共同样本来源集合作为元数据证据。

cHSPCTrack CSR `X` 为 `1,333 × 36,497`，有 `avg_day`、离散日组成、八个实验组成字段和 `total_umis` 层。观测元数据中未找到可追溯的 clone 或 lineage 字段。BMMC 解压流前八字节为 HDF5 魔数 `894844460d0a1a0a`，矩阵 shape 和模态对应关系仍待直接核验。

## 续跑准入与读出

- Cuomo 日阶段使用归档发布的 `log_normalised_counts`，读取文件至 ZIP 末尾并核对全部 11,231 个稳定基因 ID。36,044 个细胞的表达轴与元数据逐位相同。冻结 Tabula 面板中 1,664 个基因实测。此处比较在 Cuomo 自身发布表达尺度上完成。冻编码器承受与 Tabula 训练数据不同的表达尺度和 assay。具备同一 donor × experiment 下的观测群体充分性，培养实验标签可能跨留出共享。
- Jerber 使用 161,584 个未经处理细胞。将稀疏完整行重标到 CP10k，再算 `log1p`。用 Tabula 发布文件中唯一基因符号做严格映射，冻结面板中 1,880 个基因实测。不同培养重复可合并入同一 donor × pool 阶段群体，因此此处推断以群体快照为单位。供体留出共享池与样本背景，池留出可以共享供体。严格连通分量只有两个可评估。
- Parse 100K `X` 含约 1.92 亿非零存储值，逐块验证有限性，非负和整型语义基于抽样。50,000 PBS 细胞及 50,000 处理条件细胞来自 12 位供体，每位各有一个参考样本和一个终点样本。固定四折各留出三位供体。参考群体采用同终点 PBS 对照语义。逐样本数量、数据哈希与四折清单见 [parse_100k_audit.json](manifests/parse_100k_audit.json)。

R2.3 的每折供体、背景与阶段对见 `results/continuation/r23_*/split_manifest.json`。两套 RNA 实测与缺失基因清单及源文件 SHA-256 见 `results/continuation/cuomo/data_receipt.json` 与 `results/continuation/jerber_cp10k/data_receipt.json`。

BMMC 同一 90,261 行细胞轴承载 RNA 和 ADT。全部行的计数层在两种模态均有正计数，包含 13,953 个 GEX 和 134 个 ADT 特征。首轮脚本发现 36 个裸特征名重复，核验 `(模态, 特征名)` 后均唯一。四个站点留出设定同时剔除与测试站点共享的供体。证据限于配对与分组准入。 [配对审计](manifests/bmmc_admission.json) · [首轮错误](logs/bmmc_admission_initial.log)

## SE‑600M 预训练重叠

官方 SE‑167M‑Human 固定提交的公开索引列出 13,641 条训练记录及 777 条验证记录。训练索引含 13 个 Tahoe plate 路径，以及与现行 CELLxGENE Tabula Sapiens v1 集合精确相同的 5 个数据集 UUID。v1 的文件级匹配无法确定 v2.0 留出供体或细胞重叠。Cuomo、Jerber 和 Parse 的研究名及已知 accession 未在公开索引路径中精确命中。现行 CELLxGENE 的 408 个公开集合的元数据也未命中这些研究标识。归档别名、历史版本、scBaseCount 的运行编号和逐细胞身份仍缺完整交叉映射，三个基准继续标记为重叠未知。[官方语料快照](https://huggingface.co/datasets/arcinstitute/SE-167M-Human/tree/c79b15c97346a6405b476d8053e3c907664e9fb1) · [标识符核查](manifests/se600m_overlap.json)
