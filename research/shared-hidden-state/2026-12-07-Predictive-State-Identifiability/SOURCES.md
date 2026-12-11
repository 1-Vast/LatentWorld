# LW-STATE-002 N7 独立自然时序来源审计

核查日期为 2026 年 12 月 7 日。核查覆盖 5 项人类单细胞 RNA 时序，**合格独立确认组为 0**。最值得继续核实的是 GSE333707 的标准 CDM4 培养子集。其公开归档有可按细胞系和时点定位的计数矩阵，同窗筛查仍缺少可把起点与终点连成同一培养批次的标识。

准入要求是有真实采样时点、自然条件和可配对的独立培养或供体，有可追溯的实测表达入口，并通过既往暴露审计。同一培养批次、共享供体或混池造成的依赖须按连通组处理。若为破坏性测序，可用同一独立分化批次的平行培养物连接时点。重复编号相同只能提示核对该连接。此次核验使用 GEO SOFT、EBI 样本注释、论文方法、文件目录和有限的 HTTP HEAD 请求，表达矩阵内容及基因、细胞、样本间的连接键仍待核验。仓库公开访问状态与文件许可分开记录，五项的载荷再分发许可均待确认。

## 待核实的外部确认候选

### GSE333707 · 皮层类器官长期培养

论文总体设计记录 6 条细胞系的 129 个类器官，采样跨度为培养 15 天至 60 个月，其中 19 个使用改良培养基 APM。本次实际解析的 GSE333707 子系列（2026 年 8 月 22 日更新）共有 34 个 GSM。样本题录为 CDM4 下 6、9、12、18、24、36、42、60 月，包含 2 个 6 月混合基因型类器官样本。样本级目录列出 Cell Ranger 7.2.0 计数，GRCh38，10x MTX/genes/barcodes 三件套。GSM9771458 的 MTX 入口 HEAD 返回 200（12,134,236 字节），系列 TAR 目录登记 620,308,480 字节。论文还列出已核实页面存在的 Broad SCP3697 处理后数据入口和受控序列原始数据入口 dbGaP phs004871。 [原文数据可得性](https://pmc.ncbi.nlm.nih.gov/articles/PMC13581598/#notes4) · [官方 SOFT](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE333nnn/GSE333707/soft/GSE333707_family.soft.gz) · [归档目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE333nnn/GSE333707/suppl/filelist.txt) · [Broad SCP3697](https://singlecell.broadinstitute.org/single_cell/study/SCP3697)

在同一种 CDM4 培养条件下，WA01（H1）和 PGP1 在 9、12、18 月各有 2 条样本记录，11a 在 9、18 月分别有 4 条和 2 条。由此可优先核实 9→18 月的 3 条跨期细胞系及 9→12、12→18 月的 2 条跨期细胞系。题录给出各时点的 `Rep` 编号，跨时间的实际配对与培养独立性待确认。论文明确将 Velasco 的 GSE129519/SCP282 列为复用数据来源，两个归档还共享 PGP1、11a，GM 系别名待核。项目研究目录按 accession 和作者名检索时未发现 GSE333707 以该身份参与既往评价，仍须对照资产清单、细胞系和历史样本别名。 [官方样本元数据](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE333nnn/GSE333707/soft/GSE333707_family.soft.gz) · [原文数据可得性](https://pmc.ncbi.nlm.nih.gov/articles/PMC13581598/#notes4) · [前序项目来源审计](../2026-12-07-Shared-Hidden-State-Dynamics/v1/source_audit.md)

原文将补充表 1 标为样本目录。本次读取出版社该链接时，返回的工作簿是按月龄及细胞类型组织的差异表达汇总。此处记录已读取的公开汇总及附件标识差异，未用汇总结果选取候选或时间窗。PMC 的附件入口返回下载准备页。培养批次核验目前以 GEO 题录和论文方法为限。 [出版方补充表 1 入口](https://www.nature.com/articles/s41586-026-10877-x#MOESM3)

## 仅作探索或排除的来源

| 来源 | 时点、重复和数据入口 | 判定及原始证据 |
|---|---|---|
| Velasco，GSE129519 | 背侧前脑类器官，3、6 月共 21 个独立测序器官。PGP1 各时点 6 个，HUES66 只有 3 月 3 个，11a 和 GM8330 各只有 6 月 3 个。SOFT 记录每次分化取 3 个器官，补充文件为 7 份按系别、月龄和部分批次提供的表达 TXT.GZ，原始 BAM 记录指向 SRA SRP191528。PGP1 3 月表达文件的 HEAD 返回 200（329,301,790 字节）。 | **探索。** 时点与细胞系覆盖不平衡，只有 PGP1 跨两个时点，培养批次跨时点连接待核对。同时记录为 GSE333707 细胞系及潜在旧样本复用的对照。 [原文](https://pubmed.ncbi.nlm.nih.gov/31168097/) · [官方 SOFT](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE129nnn/GSE129519/soft/GSE129519_family.soft.gz) |
| Caporale，E-MTAB-14574 | 皮层类器官 scRNA-seq，实际 SDRF 共 7 个 `Source Name`，D50/D100/D250/D300 分别为 2/3/1/1，`Characteristics[individual]` 均为 `Multiplexed`。论文方法记载按条件解离 3–5 个器官，包含同一器官内的不同细胞系共培养和培养后混池设计，D100 的培养后混池样本使用甲醇固定。核实了 EBI SDRF 和 ENA FASTQ 目录字段。BioStudies 文件清单列 IDF、SDRF。作者发布的代码库有细胞条码及拆池结果，README 要求将 Cell Ranger 计数放入本地分析目录。 | **探索。** 已找到的公开元数据无法恢复单个器官身份，拆池后的细胞系也可能共享一个物理培养。若论文附档能提供培养后混池样本的批次和处理桥接表，可重新审查对应子集。 [原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11810796/) · [EBI 记录](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-14574) · [SDRF](https://www.ebi.ac.uk/biostudies/files/E-MTAB-14574/E-MTAB-14574.sdrf.txt) · [作者代码](https://github.com/GiuseppeTestaLab/organoidMultiplexing_release/tree/10ab194fbed98b999b754b7b0c57bf81f6b373a7) |
| Friedman，E-MTAB-6268 | 人 iPSC 心肌分化，D0/D2/D5/D15/D30，各 2 个有编号的重复。SDRF 的细胞系为 WTC11（dCas9-KRAB tet-on），目录列 10 份 `ReadMappedCount.txt` 和原始 FASTQ。D0 Rep1 处理后计数入口的 HEAD 返回 200（605,897,911 字节）。 | **探索。** 单一细胞系可检验限定遗传背景下的培养重复性。跨时点的 Rep1、Rep2 是否对应同一独立分化批次，仍需从方法和样本表核验。 [EBI 记录](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-6268) · [SDRF](https://www.ebi.ac.uk/biostudies/files/E-MTAB-6268/E-MTAB-6268.sdrf.txt) |
| Elorbany，GSE175634 | 人 iPSC 心肌分化，19 个 Yoruba 供体和 7 个真实时点，57 次混池收集，每次 3 条细胞系。GEO 目录列出细胞和 collection 元数据、实验设计、原始计数及 SCTransform MTX，原始读段目录指向 SRA SRP321613。 | **排除作为供体独立来源。** GEO 样本记录中的 19 个细胞系编号与项目 Strober 原始样本的 19 个编号完全一致。Strober 的 13 个供体曾进入项目心肌外测，另外 6 个存在早期时间点缺失并留有核查记录。两套数据可用于同源对照。 [原文](https://pubmed.ncbi.nlm.nih.gov/35061661/) · [官方 SOFT](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE175nnn/GSE175634/soft/GSE175634_family.soft.gz) · [本项目 Strober 样本清单](../../state-prediction/2026-12-03-horizon10/strober-source.json) · [本项目历史评价](../../state-prediction/2026-12-03-horizon10/REPORT.md) |

## 后续准入决策

优先从 Broad SCP3697 样本注释或作者样本表核对 9→18 月 CDM4 样本的 `source accession/GSM ↔ organoid ↔ differentiation batch ↔ cell line/donor`。冻结同条件时间窗、培养连通组及可交换对照后，再核对矩阵入口的基因、条码、样本连接和独立组数。若缺失的跨时点培养身份无法恢复，该来源可支持分时截面的探索分析。 [前序冻结报告](../2026-12-07-Shared-Hidden-State-Dynamics/v1/REPORT.md) · [本轮研究协议](PROTOCOL.md)
