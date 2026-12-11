# E11 自然时序与多段动作数据准入

2026 年 12 月 7 日，新增正式确认的自然培养连通分量 **0**，独立多段动作 RNA 面板 **0**，配对功能面板 **0**。`DATA_BLOCKED` 适用于此次独立确认。新找到的正常人骨髓样本中，有 **1 条三时点单供体 RNA 路径**能在 GEO 与原文补表间相互核对。它支持供体与实验层面的 D2 候选，尚未达到当前任务的培养独立性和可评分条件。原 H1 为 2/4、`FAIL`。[准入明细](evidence/data_admission.tsv) · [冻结 H1](../v1/evidence/frozen_config.json)

## 正常人骨髓红系培养 GSE222368

逐项核对了全部 37 个 GSM、作者补充方法第 1–3 页和补表 1 第 9 页。**N3** 在实验 2 的日 0、3、6 分别为 **GSM6921690、GSM6921691、GSM6921692**，RNA 各用单供体测序库。日 0 是培养前取样，日 3 取样并重新接种，日 6 再取样。两份来源在这条路径的供体和采样日上一致。培养孔、具体分装母瓶和同供体独立培养重复各自无法由已读字段确定。供体编号只在本研究内有效。[GEO 系列](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE222368) · [全部样本 SOFT](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222368/soft/GSE222368_family.soft.gz) · [作者补充方法和样本表](https://pmc-oa-opendata.s3.amazonaws.com/PMC10469080.1/BLOODA_ADV-2023-010382-mmc1.pdf)

GEO 将 GSM6921686 标为 N1 的第 3 天，只列 N2 的日 0 和 6。补表却将 N1 列入只采日 0、6 的实验 1，将 N2 同时列入实验 1 和三时点的实验 2。N1/N2 的这一天保留冲突。两个实验还复用 D1 和 D2。GSM6921693–95 是每个时点的混合蛋白记录，不能填作个人 RNA。实验 3–5 的 RNA 本身混库，作者做了基因型拆分。GEO 将最后两组三时点 RNA 的患者标为 M2/M3，论文补表的实验 5 只列 M2。N6、N7 在这两组 GSM 中重复出现。仅靠供体名称和库数无法分解出新的独立培养数。[原文研究设计](https://pmc.ncbi.nlm.nih.gov/articles/PMC10469080/) · [补表 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC10469080.1/BLOODA_ADV-2023-010382-mmc1.pdf) · [GEO 样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6921686)

Dryad v5（版本 196362）列出 CC0 的 1,402,239,587 字节 H5AD，目录 SHA-256 为 `a04c458768bcfae95559fb22f8b7b28742ca4dcbdbfe353ad2cc68a7245ceb5f`。作者分析在五个实验上选择高变基因并描述逐基因缩放。发布文件的原始层、与冻结基因轴的交集、每个物理样本能分出多少细胞尚待核对。可从对应 GSM 定位原始 SRA。当前冻结读出的日程键包括研究背景、起点时间、时长、条件和事件，两段键须精确命中训练字典。该骨髓背景没有拟合条目。把它作为确认源需预先确定支持新背景的评估协议和拟合侧基线，核实培养连接及独立错换组，并封存后再读取表达标签。[Dryad 数据卡](https://doi.org/10.5061/dryad.573n5tb77) · [固定版本文件](https://datadryad.org/api/v2/versions/196362/files) · [日程键](../v1/code/remote/probe.py) · [冻结读出](../v2/independent_reader.py)

## 2026 年公开候选

| 来源 | 样本级结果 | 当前资格 |
|---|---|---|
| 皮层类器官 GSE333707 | 逐项读取 34 个 GSM。标准 CDM4 条件下，H1 和 PGP1 各自在 9、12、18 月各有两个样本。附表给出细胞系、月龄和重复数，但没有跨月龄的分化批次或母培养 ID。 | D1。Rep1/Rep2 无法连成轨迹。9 月至 18 月这批条目在实际样本目录中列为新生成。论文还复用其他月龄/来源数据，PGP1、H1 等细胞系身份仍要跨库核查。[原文](https://www.nature.com/articles/s41586-026-10877-x) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE333707) |
| 脂肪祖细胞分化 GSE301263 | 12 个 GSM，六位供体日 0 各一条，日 1 和 3 全部来自 subject6。两种持续分化条件共用 GSM9078958。各条件各有一套标为 rep1 的日 1、3 样本，rep2 仅有日 1。 | D1。三个时点的供体和条件明确，GEO 未给出同一物理培养的继承键，两套条件只提供一个供体背景。各 GSM 有按基因的 MTX、features、barcodes 文件入口。[样本清单](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE301263) · [实际 SOFT](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE301nnn/GSE301263/soft/GSE301263_family.soft.gz) |
| IRIS hM_d7、hE_d8，GSE327767 | 两个 GSM 均列 H1A。分别对两份 `cell_metadata.csv.gz` 发出 16 KiB Range 请求，均返回 206。表头为 `barcode,TgfB_class,Wnt_class,Fgf_class,Bmp_class,RA_class,Shh_class,signal_code`。原文说明两个筛选均在末段测序，并于每个筛选内混池，分别有 55 个恢复的条件条码。 | 对实测时间路径仅能定位终点表达及条件。已核验文件缺少实测中段 GSM、分培养 ID 和生物重复映射。条码设计不能代替这些连接。未经证实的跨项目 H1/H1A 样本重叠仍保留为未知。[原文](https://www.nature.com/articles/s41592-026-03213-8) · [hM_d7](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9665566) · [hE_d8](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9665567) |
| cHSPCTrack，GSE334867 | 23 个 GEO 题录给出 donor E 编号与 10x 建库，例 GSM9798704 和 GSM9798706 都列 E1。GEO 登记克隆注释 H5AD 和 metacell H5AD。既有独立项目归档已连接 185 个有三次采样的克隆孔，实验 4/5/6 分别 6/85/94 孔。 | **历史 D2**。已按整实验实际评价。现有核验没有把每个孔的局部 `vireo_donor` 连至跨实验的 E 供体编号。185 孔不增加本轮独立确认数。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334867) · [已暴露的设计](../../2026-12-04-second-core/population/clonal/design.json) · [历史评估](../../2026-12-04-second-core/population/clonal/REPORT.md) |

**类器官附件纠错。** 已检查出版方各 XLSX 的工作表目录。网页将 MOESM3 标作样本表，其工作表名实际为按月龄和细胞类型的差异表达。包含真实样本目录的是 **MOESM11**，20,061 字节，SHA-256 为 `7eab1c8fc1a4eae772366681a489bc0629ae71c12a83c9a7e9ea961e8f74f759`。目录按条件和时点列汇总与重复数。Broad SCP3697 的公开目录确实列出 `Full_BSCP_Metadata_Timeseries_Plus_APMvCDM4.txt`，177,413,203 字节；匿名 stream 与 download 入口本次均返回 401，未检查列或行。[实际样本目录](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-10877-x/MediaObjects/41586_2026_10877_MOESM11_ESM.xlsx) · [Broad 公开文件表](https://singlecell.broadinstitute.org/single_cell/api/v1/site/studies/SCP3697) · [前序审计](../../2026-12-07-Predictive-State-Identifiability/SOURCES.md)

**IRIS 对照。** 独立核对 GSE289836 官方条码映射说明，该表限定为 hM_d4 batch 5，含 15 个中段和 81 个末段设计条码。两个 GSM 分别对应条码库与表达库。已打开并评分的 hM_d4 不能作为新外测。作者代码的元数据辅助脚本将三个筛选概括在 GSE289836 下；逐样本登记将 hM_d7、hE_d8 的细胞元数据和矩阵列在 GSE327767。出版社的补表 1 标为统计 P 值表。其余源数据附件的目录说明以图中分析结果为主，未逐行核查其所有附表。[官方映射说明](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289836/suppl/GSE289836_README_barcode_mappings_annotated.txt) · [固定版本作者脚本](https://github.com/Pulin-Li-Lab/IRIS-signaling-inference/blob/5cda721c4c852bd3bb2c4830f4fb5b07bdfa3a67/reproducibility/scripts/fetch_geo_metadata.sh) · [前期 hM_d4 核查](../../v5/2026-12-03-report10/history/REPORT.md)

## 已暴露的基线与覆盖边界

准入 TSV 共 287 行。其中 263 行重建冻结清单中所有可首尾连接的两段窗，训练、开发和历史各 145、57、61 行，属于物理样本索引。实际严格评分要再取合法错换等约束的交集；82/33/43 才是原读出的拟合/开发/历史窗数。其余 24 行是有设计缺口的样本记录、未配对的时点集合或已暴露研究汇总，`record_kind` 指明层级。相对证据路径均以 v3 目录为起点，`NA` 表示未登记或当前来源不足以核定。[准入 TSV](evidence/data_admission.tsv) · [原读出逐边表](../v2/evidence/reader_edges.csv)

Cuomo/Jerber 使用冻结的物理身份和既有 train、inner-development、historical-development 角色。同一 HipSci 供体跨研究连接，重叠系列、公共起点、克隆姐妹、共享母池和同一路线的技术重复均保留相应依赖。WM989 有真实分支，路线共母池且每路线单库。CHLA-9 的同板三孔是技术重复，缺逐谱系恢复小时。A375 的同号重复缺少母培养与分流记录。Busch 已有配对来源和功能测量，但历史评价、继承亲本和重复层级限制独立确认。LARRY 持续培养及 CellTag-multi 的已用鼠克隆资料仅提供原设计范围内的历史监督。[冻结身份表](../v1/evidence/split_manifest.json) · [WM989 与 A375](../../2026-12-01-predictive-state/sequence-audit/REPORT.md) · [CHLA-9 与 Busch](../../2026-12-04-stage2-release/EVIDENCE.md) · [CellTag](../../origin-state-prediction/2026-12-03-origin-information50/REPORT.md)

新候选经非二进制工作区文本按研究号、代表 GSM 或论文标识检索，排除本次 v3 之后，没有找到 GSE222368、GSE301263 的既往具名使用。这个范围未覆盖匿名供体别名、所有外部预训练资产和压缩载荷。上述两项只标记元数据已读、标签未读、历史个体重叠未完全排除。所有本轮新候选均未开启表达矩阵、功能标签或拟合新组。GEO 开放题录与载荷授权分开，除已特别标明的 Dryad CC0，其余来源的独立数据再分发许可未核实。[Dryad 版本及许可](https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.573n5tb77) · [项目预训练候选目录](../../2026-12-04-pretrain-corpora/candidate-static-assets.json)
