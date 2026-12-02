# 每隔 24 小时实测的同供体 T 细胞群体 RNA

两项研究都采集了同一供体来源、沿固定培养日程生长的细胞群体。每个时点收获不同细胞，独立评估单位为供体。各研究的 0、24、48、72 小时均有实测值。两个时间窗可以从同一条四点轨迹产生，但必须跟随同一供体划分。GSE140244 的固定培养条件包含标准 T 细胞活化刺激，GSE197067 只纳入未刺激对照。检索和文件核验日期为 2026-12-03（北京时间）。

| 研究 | 供体与配对依据 | 纳入面板 | 原始表达单位 |
|---|---|---|---|
| GSE140244，Gutierrez-Arcelus 等 | 24 名无自身免疫病供体的记忆 CD4 T 细胞，每名供体按时点分孔。作者样本表的 Donor_ID、Time_point、Replicate 和 GEO 的 GSM 特征逐项一致。24 名供体均有 A 系列，2 名额外有 B 系列；统一取 A。TB03073703 和 TB03074306 缺少 48 小时而剔除。 | 22 名供体 × 4 个时点 × 57,820 个基因，88 个样本 | 提交者公布的 featureCounts 整数计数，hg19、GENCODE v19。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140244) · [作者原文](https://pubmed.ncbi.nlm.nih.gov/32066938/) · [计数和映射文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE140nnn/GSE140244/suppl/) |
| GSE197067，Rade 等 | 4 名健康供体的泛 T 细胞。作者明确列出四名个体及同期未刺激对照；GSM 的 biological replicate 与样本标题的 D1–D4 完全吻合。逐时点筛选 activation 为 Not activated，包括共享基线。每供体每时点一个表达样本。 | 4 名供体 × 4 个时点 × 58,676 个基因，16 个样本 | 提交者公布的 HTSeq 整数计数，GRCh38、GENCODE v29。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE197067) · [作者原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10722659/) · [计数文件](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE197nnn/GSE197067/suppl/) |

## 数值和可复现性

每个样本按全部提交基因的计数总和换算 CPM，再加一取自然对数并保存为 float32。基因顺序沿用原矩阵，移除 Ensembl 版本后缀，保留全部基因和零值。源计数、GEO 样本映射、逐文件 SHA-256 及下载回执位于 `D:/cell/remote/lcw_horizon10_20261203`。下列 SHA-256 在本地下载时计算，来源目录未给出发布者哈希。

| 产物 | 字节 | SHA-256 |
|---|---:|---|
| GSE140244-paired.npz | 5,750,424 | 038695d51c5366cd6058dbd750dc0c5217fd2e18a17183449a066a53b39952ad |
| GSE197067-paired.npz | 1,282,072 | 5acb03704db7bfd703a4660ce92b727d1bb38bec10a69b92de2b849b2f300d57 |

在本目录运行 `python prepare_paired_tcells.py D:/cell/remote/lcw_horizon10_20261203`。脚本的 FILES 字典固定了五份 GEO 输入的相对下载地址和 SHA-256。每份 NPZ 包含 `x`、`groups`、`ids`、`genes`、`times`、`study`、`condition` 和 `sources`。每份 `*-sample-map.tsv` 记录供体、时间、源列名、GSM 和计入归一化的读段数，两份输出均保存在输入文件所在目录。

筛选时逐项检查官方样本表、完整时间网格、组内唯一性、非负整数计数和可读的 NPZ。对每份输出全部样本检查，反变换的 CPM 总和均在百万分之一相对误差内。另用独立的逐行读取方式分别重算三个样本的全部基因。GSE140244 抽查 GSM4157940、GSM4158093、GSM4158032，最大绝对差为 4.71×10⁻⁷。GSE197067 抽查 GSM5907995、GSM5908019、GSM5908037，最大绝对差为 4.76×10⁻⁷。

两研究中细胞亚型、培养条件、定量流程及基因组注释版本均有差异。跨研究报告应保留研究标识。所用文件为 GEO 无需登录即可下载的处理后计数和元数据。GSE197067 作者说明，供体同意范围不涵盖原始测序数据公开。[GSE197067 数据访问声明](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE197067)
