# GSE163014 的独立患者与实测分支

**本轮可从公开文件核实并评分的“患者 × 访视 × 成对后缀”数为 0。** 研究确实对同一份患者样本实施了两种后续处理。公开计数保留到混池技术孔，缺少把细胞连回匿名患者、访视和刺激条件的表。这一来源不计入外部验证队列。核查日期为 2026-12-11。[GEO 研究记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163014) · [原文方法及附件](https://pmc.ncbi.nlm.nih.gov/articles/PMC7813999/)

## 实验中的配对

15 位肾移植受者随机分到标准治疗组（8 位）和标准治疗加托珠单抗组（7 位）。采血安排为治疗前及第 3、6、12 个月。每份 PBMC 在刺激前一分为二，一半接受抗 CD3/CD28 刺激，另一半在相同条件下培养，两臂均在 24 小时后读 RNA。患者是独立随机单位，访视和分样在患者内重复。论文记载两个处理日共收集 90 份样本、4 份因细胞数不足被排除，因此不能从设计上补出 120 份合格文库。未刺激臂提供同钟点对照，不能充作刺激前的实测切点 RNA。[受试者、采样与分样](https://pmc.ncbi.nlm.nih.gov/articles/PMC7813999/#s2)

## 从表达矩阵能连接到哪里

| 资料 | 已核实的粒度及连接限制 |
| --- | --- |
| GEO 样本表与计数文件 | GSM4970234 至 GSM4970257 对应 2 个实验处理日 × 每日 4 个混池 × 每池 3 个 10x 技术孔。此处的 day 不是临床访视。GSM 样本描述提供技术孔及 PBMC 来源。系列归档为 4,145,930,240 字节，文件清单列出 24 个过滤计数矩阵包。代表性 GSM4970257 的内部条码表有 41,325 行，每行仅有一串标准 10x 条码。 [样本表示例](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4970234) · [系列矩阵](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE163nnn/GSE163014/matrix/GSE163014_series_matrix.txt.gz) · [文件大小及清单](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE163nnn/GSE163014/suppl/filelist.txt) |
| 原始测序及作者分样注释 | BioProject 登记 24 个 SRA 实验及约 0.54 TB 数据。作者将混池内的匿名基因型与独立 SNP 芯片匹配，再添加临床组、时间和刺激标签。作者根据第 2 天预定混池成员修正患者 5 和 6 的归属，并将患者 2 的低数目细胞归为身份未定。附件为 6 幅图，第一幅显示匹配热图，未提供逐条码的最终归属表。 [BioProject](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA684327) · [作者数据分析](https://pmc.ncbi.nlm.nih.gov/articles/PMC7813999/) · [补充图 1](https://figshare.com/articles/figure/13520552) |
| CNCB Gene Expression Nebulas | 公开元数据为 24 行 × 66 列。逐行核查发现 `Case1` 全属处理日 1，`Case2` 全属处理日 2，`Treatment` 对所有行均为 `Tocilizumab`。下载目录按 24 个 GSM 拆分，代表目录含条码、特征、计数矩阵及质控报告。把这两类当作患者随机组会把实验日误作药物前史。 [样本元数据](https://download.cncb.ac.cn/gen/GEND000423/GEND000423-meta.txt) · [代表下载目录](https://download.cncb.ac.cn/gen/GEND000423/GENDX000423/GENS00053697/) |

另按 accession、第一作者及 DOI 搜索作者公开代码及再分析资源，并查询了 CELLxGENE、UCSC Cell Browser、Hugging Face 数据集索引。核查可见记录未发现附有最终条码注释的研究对象。这个结果限于已核验的公开索引。[CELLxGENE 公开集合](https://api.cellxgene.cziscience.com/curation/v1/collections) · [UCSC Cell Browser 目录](https://cells.ucsc.edu/dataset.json) · [Hugging Face 检索](https://huggingface.co/api/datasets?search=GSE163014)

## 哪份资料能恢复检验

最小补充材料是匿名映射 `(GSM, barcode) → (subject_id, visit_month, randomized_arm, stimulus, singlet/QC)`，或能无歧义拼出这些列的实验分样表与条码表。它需要包含作者对患者 2、5、6 的处理。临床实名和个体基因型均无需提供。即使重新处理测序，也仍需实验分样标签才能区分同一供体的访视及两个后缀。用终点 RNA 预测刺激身份，再以同一批 RNA 计分会向评估引入目标信息。

映射齐备时，可在每一位患者、每一次真实成对访视、同一细胞类型内估计 24 小时刺激差。两组各自比较该差相对基线的改变，再按患者等权比较随机组；全患者留出能检验向新人迁移。每人只接受一种随机前史，因此直接可观察的是本人分样后缀差，以及不同患者组间该差如何变化。当前归档仅登记来源与可识别范围，无远程下载或训练任务。
