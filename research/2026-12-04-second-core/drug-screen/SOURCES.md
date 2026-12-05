# 药筛数据取用与样本连接

| 数据 | 原文件 | 匹配与用途 |
| --- | --- | --- |
| GSE298261 表达 | [作者 FPKM](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE298nnn/GSE298261/suppl/GSE298261_gene_fpkm.txt.gz) | 对 Ensembl ID 去版本，按冻结的人类词表排序。RNA 按 A204/G402、亲本或耐药状态匹配，每种状态有两份 RNA。 |
| 肉瘤药筛与生长 | [作者源数据表](https://www.ebi.ac.uk/biostudies/files/S-EPMC12334625/42003_2025_8652_MOESM2_ESM.xlsx) | Figure 2、5，Supp 3、5 用于九浓度活率面积。Figure 1G 单独代表 14+14 天；长程 RNA 缺少这个时点。只有 A204 具备共同 58 药完整面板。 |
| GSE166425 表达 | [作者计数](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE166nnn/GSE166425/suppl/GSE166425_countTable.csv.gz) · [样本映射](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE166nnn/GSE166425/matrix/GSE166425_series_matrix.txt.gz) | 用记录中的样本描述后缀对应矩阵列，再按标题对接谱系名。起点仅一份亲本，终点 RNA 是各自产生的耐药谱系。 |
| 淋巴瘤药筛 | [作者补充表 S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC8971507.1/41598_2022_9319_MOESM6_ESM.xlsx) | 按 `Pac_` 后的谱系名精确连接。log2FCs 为对亲本同药的相对 EC50，EC50s 用于另行核查绝对药效。 |

完整下载件、整理矩阵与模型均保留在授权服务器。每个原文件的 SHA-256、独立重跑目录及数值校验条目可以直接检查。[校验清单](replay.json)

在远端运行 `python prepare.py sarcoma lymphoma` 生成研究面板，`python rerank.py --freeze CHLA A673 sarcoma lymphoma` 先在既有两组开发数据定超参数，再在两个新队列的训练折内拟合。`python audit.py` 检验四药菜单、两段真实日程和测试数据泄漏。`python lymphoma_controls.py` 复算培养混杂和实际绝对效力两个终点。`python replay.py` 在新子目录从原文件开始重建并逐值核对原主检验。既有开发面板只读使用 `/root/autodl-tmp/lcw_second_action.W5L2yXz4/panels`，正式人类词表取自 `/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv`。
