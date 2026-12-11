# RNA 数据来源与实验单位

## 人 A549 细胞的地塞米松再刺激

Bothe 等用 100 nM 地塞米松或 0.1% 乙醇处理 4 小时，洗脱 24 小时，再用这两种处理之一刺激 4 小时。两段处理完整交叉。第 32 小时每格有 3 个培养群体的 RNA 文库，切点第 28 小时缺少独立 RNA 文库。作者对每格重复编号 1–3，公开记录没有给出跨处理臂的母培养对应关系。SDRF 的 24 行对应 12 个双端文库（ERR5000295–ERR5000306）。[论文](https://doi.org/10.26508/lsa.202101080) · [E-MTAB-9923](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-9923) · [作者逐文件 SDRF](https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/923/E-MTAB-9923/Files/E-MTAB-9923.sdrf.txt)

图 3 使用总 RNA 测序中的**内含子计数**衡量新生转录。BioStudies 的处理后文件是三张 DESeq2 对比汇总表。本包从相同 12 个原始测序文库取得 NCBI 统一重分析的**基因级计数**，保留可为小数的计数，计算各文库全基因分母的自然对数 `log1p(CPM)`。论文先验标记 ZBTB16 与对照 FKBP5 的来源，及两种读出的差异，应随标记结果一起解释。[论文图 3、4](https://pmc.ncbi.nlm.nih.gov/articles/PMC8403771/) · [NCBI RNA-seq 处理说明](https://trace.ncbi.nlm.nih.gov/sra/docs/sra-rna-seq/) · [逐文库索引](https://sra-rnaseq-analysis.s3.amazonaws.com/content.tsv)

## 雌鼠肝组织的禁食与再喂食

GSE212776 的 RNA 子集为 GSM6547569–GSM6547580（PRJNA877234）。两组有 4 周不同饲喂史，URF 自由进食，ADF 交替自由进食 24 小时、禁食 24 小时。两组随后均禁食 24 小时，一批小鼠在禁食结束时取肝，另一批再自由进食 24 小时后取肝。因此末次两格同时包含再喂食和另外经过的 24 小时。四格各有 3 只独立小鼠，取肝是终末采样，跨臂的 1–3 仅作平衡编号。逐 GSM 的 NCBI 基因计数下载地址与 MD5 见同包 `ncbi_other_sources.tsv`。[原论文及图 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11724283/) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212776) · [RNA 样本的处理记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6547578)

## 小鼠 C10 细胞的 C/EBPα 脉冲

测序数据属于 GSE72488 的 RNA 子系列 GSE72487，BioProject 为 PRJNA294145。GSM1863169–GSM1863186 依序对应 SRR2192274–SRR2192291，每组三份生物学文库。Bio1–3 的跨时点母培养关系没有逐份登记。三种可追溯的提交记录如下，表中将文件名缩写为条件和时点，原字符串可由链接逐一复核。[RNA 子系列](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72487) · [逐样本标题及 bigWig 文件名](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE72nnn/GSE72487/matrix/GSE72487_series_matrix.txt.gz) · [每组三个重复中第一份的 SRA 原始 FASTQ 文件名，见 XML 中 Original 项](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=sra&id=SRR2192274,SRR2192277,SRR2192280,SRR2192283,SRR2192286,SRR2192289&retmode=xml)

| Run 尾号（前缀 SRR219） | GSM 标题 | bigWig 文件名 | 原始 FASTQ 文件名 |
|---|---|---|---|
| 2274–2276 | 首段诱导 | 首段诱导 6 h | 6hr Pulse |
| 2277–2279 | 诱导后洗脱 | 首段溶剂 6 h | 6hr Veh |
| 2280–2282 | 诱导后再刺激 | 诱导后洗脱 6 d | Day6 Pulse / Pulse-6day_chase |
| 2283–2285 | 首段溶剂 | 对照后洗脱 6 d | Day6 Veh / Veh-6day_chase |
| 2286–2288 | 对照后洗脱 | 诱导后洗脱再刺激 13 h | 13hr Pulse |
| 2289–2291 | 对照后再刺激 | 对照后洗脱再刺激 13 h | 13hr Veh |

标题与 bigWig 条件在 12/18 个文库上冲突。原始 FASTQ 文件名支持 bigWig 的分组顺序，但最后六份的原始文件名未说明 13 h 对应哪次处理。论文图 1C 描述 6 h 或 12 h 首段、6 d 洗脱、6 h 再刺激；补充表 S1 是基因级结果，没有文库到图 1C 条件的对照表。可按归档阶段做敏感性分析，尚无法核实末段的物理时长。末段两组均标注再刺激，缺少同期继续洗脱的 RNA 对照。[原论文图 1C](https://pmc.ncbi.nlm.nih.gov/articles/PMC5288571/) · [作者补充材料](https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/571/S-EPMC5288571/Files/MCB.00372-16_zmb999101414s1.pdf)

## 健康人骨骼肌的停训与再训练

表达读出采用作者提供的 Cufflinks FPKM，转换为自然对数 `log1p(FPKM)`。不同活检按 Ensembl 基因编号对齐，并保留原始测量状态。[GSE60833 的样本与附件](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60833)

Lindholm 等随机选择一腿训练 12 周，另一腿保留为未训练对照。双腿休息 9 个月后均再训练 12 周。GSE60833、GSE60590 和 GSE58608 收录同一人群的部分样本，应按供体、腿侧和活检时点连接。第二期前后两腿均有 RNA 的 9 名供体为 4、5、9、12、13、16、20、26、27，共 36 次活检。其中 4、5、12、16、20、26、27 的第一期训练末也有双腿测量。可在同一供体内比较既往训练腿与对照腿在共同再训练前后的变化；第二期缺少同期未再训练的腿。独立重复单位为供体。[论文](https://doi.org/10.1371/journal.pgen.1006294) · [作者样本资料](https://journals.plos.org/plosgenetics/article/file?type=supplementary&id=info:doi/10.1371/journal.pgen.1006294.s007) · [GSE60833](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60833) · [GSE60590](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60590) · [GSE58608](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE58608)

上述 9 人在第一期训练末可取得 8 份训练腿活检（T2，均属 GSE60590）和 8 份对照腿活检（U2，均属 GSE60833）。在这一起始时点，腿的训练史与数据子系列完全重合。第二期 36 份活检均属 GSE60833。[GSE60590](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60590) · [GSE60833](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60833)

## 健康人双腿训练前后的单侧急性运动

Popov 等先后在两个月双腿有氧训练前后开展同一项单腿测试。右腿完成 60 分钟膝伸展，左腿同钟取样作为未作局部运动的对照；两腿均经历全身运动、饮食和时间变化。每次测试前 48 小时还做过右腿递增负荷测试。原研究 10 名男性中，7 人的 RNA 质量和数量足以建库。RNA 实测为运动前基线及运动结束后 1 h、4 h，运动结束后 2 分钟另取的活检未用于 RNA 测序。84 个文库完整覆盖 7 人 × 2 个训练期 × 2 条腿 × 3 个 RNA 时点。基线的腿侧标签只表示随后承担的运动角色。供体内可比较同次同钟的两腿及同一腿的恢复变化。训练前后顺序固定，两期均无独立的未训练同期队列。[原论文图 1](https://doi.org/10.1152/ajpendo.00449.2018) · [GSE120862](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120862) · [PRJNA494771](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA494771)

GSM3417304–GSM3417387 的作者标题与 FPKM 表中 84 个列名一一对应。GEO 供体 1–7 对应实验室文库前缀 1、3、4、5、7、8、9。供体 1–4 各 12 份均由 HiSeq 2500 测序，供体 5–7 各 12 份均由 NextSeq 500 测序。两个平台登记了相同的提取、poly(A) 选择和建库流程。HiSeq 供体 1、2 在两期分别用 L001、L002，供体 3、4 分别用 L003、L004；每人每期的两腿和三个时点同 lane，NextSeq 文库描述未提供 lane。平台与供体重合，HiSeq 的 lane 随训练期改变。使用作者 FPKM 的自然对数 `log1p(FPKM)`，按 Ensembl Gene ID 对齐。[HiSeq 逐样本记录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120862/matrix/GSE120862-GPL16791_series_matrix.txt.gz) · [NextSeq 逐样本记录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120862/matrix/GSE120862-GPL18573_series_matrix.txt.gz) · [作者 FPKM 矩阵](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120862/suppl/GSE120862_FPKM.txt.gz)
