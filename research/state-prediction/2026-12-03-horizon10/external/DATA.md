# 外部 24 小时群体表达面板

用途为同一研究内按独立个体留出的探索性群体表达拟合。输出的 `times` 单位为小时。`groups` 对应独立个体，`ids` 对应轨迹，`sample_ids` 保存各时间点的 GEO GSM 记录。来源和文件核验于北京时间 2026-12-03。

## GSE56931 人体睡眠剥夺与恢复

Arnardottir 等从 14 名成人每隔 4 小时采集全血，共计划 19 次，公开数据保留通过质控的 249 张人类 Affymetrix GPL10379 芯片。每对双胞胎最多招募一人。主面板取每位受试者每天 08:00 的样本，包括第 1 天基线、第 2 天刚开始睡眠剥夺、第 3 天连续清醒 24 小时、第 4 天一夜恢复之后。GEO 将第 2 天 08:00 的样本标为 `baseline`。结构化 `patient`、`day`、`hour` 与矩阵列 GSM 顺序直接关联，14 人均有完整 4 点，56 个 GSM 各用一次。研究专门按睡眠剥夺反应招募 7 位敏感及 7 位耐受者，且只有一个顺序固定的观测方案。芯片读数对应全血群体表达。 [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4173916/) · [GEO BioProject](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA244978) · [GEO Series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56931) · [GPL10379](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10379)

发表者对研究的 249 张通过质控的芯片使用 RMAExpress 1.0.4 做 RMA，含跨芯片分位数归一化。公开矩阵保留该整队列预处理，之后按人留出仅适用于下游拟合和评估。构建面板时使用 GPL10379 注释保留明确映射到一个 Entrez ID 和一个基因符号的探针，在每个样本内对同符号的探针值取算术均值。基因列表只由注释和矩阵已有探针决定。 [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4173916/) · [样本预处理记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM1371760)

本机文件 `D:/cell/remote/lcw_horizon10_20261203/second/gse56931_24h.npz` 含 14 个独立人、4 个时间点 `[0, 24, 48, 72]` 与 20,754 个唯一基因符号。已用 `allow_pickle=False` 加载检查，`x` 维度 `(14, 4, 20754)`，类型 `float32`，数值均有限。文件 4,163,502 B，SHA-256 `67d0eb7e836735523858fd4aa649202e2f0119366bb40623b0eb84ad3a1168a2`。

| 公开输入 | 实测字节 | 本地 SHA-256 |
| --- | ---: | --- |
| [GSE56931 Series Matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE56nnn/GSE56931/matrix/GSE56931_series_matrix.txt.gz) | 51,487,791 | `cd20a18fbfb55eb9663ec1a2e8a847eb5b85808979d0fd84f89c6f952c0a5330` |
| [GPL10379 注释，2016-08-09](https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10379/annot/GPL10379.annot.gz) | 8,197,525 | `c25fdff86787178767349e8a467fab42d780959cd035b0c3381eac2aefb4e602` |

从项目根目录运行 `python research/2026-12-03-horizon10/external/prepare_gse56931.py D:/cell/remote/lcw_horizon10_20261203/second`，脚本从该数据目录读取两个压缩输入，并将 NPZ 写入同一目录。

## GSE250058 未给药大鼠全血

Chen 等在六只 Sprague–Dawley 大鼠连续 21 天每日取全血。研究报告的采样时间为每天 10:00–10:37，面板用研究日标记的名义 24 小时时间轴。GEO SOFT 的 `tissue` 和 `treatment` 分别限定 `whole blood`、`No Drug Usage`，恰好得到 126 份。逐只以 GSM 标题中连续出现的动物编号连接样本，用性别、重复号与采样日期交叉核对。`F6` 和 `6F` 都是雌性重复号 3，日期连续，故统一为 `6F`。六只动物分别为 `1M`、`2M`、`3M`、`4F`、`5F` 和 `6F`。论文发现反复采血本身会改变全血转录组，观察到的动态应放在该采样流程下解释。 [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12513168/) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250058) · [首个样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7972530) · [最后一个样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7972655)

输入为 GEO 每个 GSM 的 HISAT2 比对后处理计数 CSV，参考 mRatBN7.2。CSV 实际字段为 `transcript_id`、`counts` 和 `Gene_Name`。把每个样本内具有相同符号的转录本行计数加总，符号词表为入选文件中的基因符号并集，未出现的符号计为零。每个样本按其计数总量单独做 `log1p(CPM)`。论文另有基于整批样本几何均值的下游归一化，面板重建直接使用 GEO 逐样本计数。 [样本处理说明](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7972530) · [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12513168/)

本机文件 `D:/cell/remote/lcw_horizon10_20261203/second/gse250058_control_24h.npz` 含 6 个独立动物、21 个时间点 `[0, 24, …, 480]` 与 22,460 个唯一基因符号。已用 `allow_pickle=False` 加载检查，`x` 维度 `(6, 21, 22460)`，类型 `float32`，数值均有限。文件 4,176,675 B，SHA-256 `bf3031b49bccce762546a3c5686705e982b3785b84737b31acb6531e3097b518`。

| 公开输入 | 实测字节 | 本地核验 |
| --- | ---: | --- |
| [GSE250058 SOFT](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250058/soft/GSE250058_family.soft.gz) | 48,637 | `fc5779a23319792efc9e16c9ccdf7f4b51e2410e5f00e1fe06df19740e81d736` |
| GSM7972530–GSM7972655 的 126 个计数文件，SOFT 的 `!Sample_supplementary_file_1` 逐项链接 | 56,756,468 合计 | 逐件与下载回执一致。按文件名排序，以 `文件名 SHA-256\n` 拼接所得清单的 SHA-256 为 `ebba2ee518eb8e211b17044f838b3f148b6ef22f10c854283f92d957a213c355` |

从项目根目录运行 `python research/2026-12-03-horizon10/external/prepare_gse250058_controls.py D:/cell/remote/lcw_horizon10_20261203/second`。脚本从该目录读 SOFT，从子目录 `rat` 读按 `GSM编号.csv.gz` 保存的 126 个样本文件，并将 NPZ 写入数据目录。

## 其他候选的采样限制

| 研究 | 关键限制 |
| --- | --- |
| [GSE312393 肌肉运动恢复](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE312393) | 急性运动为运动前与 24 小时两点，六周是另一项干预。 |
| [GSE252357 阻力运动](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE252357) | 运动前、0.5、3、8、24 小时五点。 |
| [GSE241132 人体皮肤伤口](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE241132) | 完整皮肤、伤后 1、7、30 天。 |
| [Bouwens 等 48 小时人体禁食](https://pubmed.ncbi.nlm.nih.gov/17991667/) | 4 名健康男性同人 0、24、48 小时的采样设计符合时间条件。已找到论文结果及补充表说明，逐人完整处理表达矩阵的公开入口待确认。 |
