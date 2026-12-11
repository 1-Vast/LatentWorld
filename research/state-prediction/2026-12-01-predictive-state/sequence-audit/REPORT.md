# 公开顺序数据核验与R8量化回执

2026-12-01。本轮核验四个点名记录，并在GSE306207官方TPM小表上完成R8。该数据支持同一初段之后的两种末段终点对比，当前字段不足以识别反向顺序或完整时序交互。本文给出可估计量、设计秩与实测中间态持久性检查。未提出新的动作、剂量或实验工艺。

## 1. 原始记录分别支持什么

| 记录 | 已核实的起点、中间、终点与匹配 | 重复及限制 | 原始来源 |
|---|---|---|---|
| GSE253739 | WM989经转录条码标记并扩增后分成三种首段，再各分三种次段，首段与次段各四周。官方12样本为3个首段与9个次段，确实覆盖反向组合和持续处理。clone barcode连接不同采样的同克隆后代。 | GEO每路线仅一库，库数不能当独立重复。未采同一个细胞的两次表达。完整clone-ID到cell映射需关联作者条码处理产物，GEO列出的10x cell barcode本身不等于clone barcode。本次未下载矩阵或完成该映射。 | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE253739)、[Cell Systems原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11003565/) |
| GSE306207 | A375初段72h测量，另有初段后再72h撤药及顺序终点，后两者可同144h比较。官方8样本、四组。 | 两个编号重复，独立生物重复、配对分流身份和DMSO采样时长未单独声明。无反向、后段单药或完整匹配零参考。属于不同群体的破坏性测量。 | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306207)、[样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9194779) |
| cHSPCTrack | 人循环HSPC克隆追踪，原文Fig.4有第3、7、10天克隆内状态分布，表达与转录条码连接同克隆后代。起始细胞、多个时间和培养背景可支持谱系动态问题。 | 多种培养背景不能自动等价为动作换序。逐样本donor、replicate与每条路径映射本次尚未完成，所以不报编造重复数。公开代码给出含clone信息的h5ad与metacell数据。 | [Blood原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13675887/)、[GSE334867](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334867)、[作者代码](https://github.com/tanaylab/cHSPCTrack) |
| SequenTx | Nature Machine Intelligence原文的学习环境以细胞状态、动作与转移组成，官方代码将其称为理论概念验证。GSE306207由官方GEO web link关联同一DOI，为其真实RNA验证子集。 | 学习环境的模拟步数、不同实验任务的验证、以及GSE306207的两段真实测量须分别解释。不能由框架具备序列接口推断公开RNA覆盖全部顺序。 | [原文](https://www.nature.com/articles/s42256-026-01192-1)、[官方代码](https://github.com/DELTA-TJ/SequenTx) |

GSE253739对应 *Clonal differences underlie variable responses to sequential and prolonged treatment*，DOI `10.1016/j.cels.2024.01.011`，2024-02-23在线、2024-03-20卷期。cHSPCTrack对应 *Human HSPC clones balance stochastic diversification with cytokine-induced differentiation*，Blood 2026，DOI `10.1182/blood.2026033834`，2026-10-08卷期。SequenTx正式题名为 *Reinforcement learning-based design of sequential drug treatment targeting the evolving tumour landscape with SequenTx*，DOI `10.1038/s42256-026-01192-1`。GEO GSE306207摘要仍称AlphaTherapy，DOI与官方仓库的SequenTx一致，保留原记录命名差异。[Schaff原始书目](https://pubmed.ncbi.nlm.nih.gov/38401539/) · [cHSPCTrack原始书目](https://pubmed.ncbi.nlm.nih.gov/42520198/) · [SequenTx原文](https://www.nature.com/articles/s42256-026-01192-1)

cHSPCTrack官方GEO说明人样本原始序列因可识别性未提交；作者公共S3提供重画图所需处理数据。因此“GEO没有原始序列”与“处理数据不可获取”应分别判断。本次只核查获取说明，未下载整套h5ad。[官方GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334867) · [作者数据说明](https://github.com/tanaylab/cHSPCTrack)

## 2. R8的实际输入与预登记

本次第8轮采用GSE306207官方 `GSE306207_A375_Seq_All_Samples_TPM.xlsx`，3,005,866字节，62,710个唯一Ensembl基因，8列实测TPM。原始文件与两个系列的完整series/sample SOFT保存在 `source/`。在读取列名与字段后、计算表达结果前写 [R8预登记](R8-protocol.md)。本轮读取表格时采用已安装的pandas Excel读取功能，仅分析既有工作簿，未创建或改写源工作簿。

原始文件SHA-256为 `5ec2d9ded179e501a194376b39110e3ccf01dd6457d26c42b0c8c60f14239e01`。样本列NC、IBET726、IBET726W、726_Oxa对应GEO的DMSO、初段、撤药、顺序组；S1/S2对应样本标题1/2。这里将其解释为编号重复，不假定同编号代表连续追踪的同一培养孔。

## 3. 设计秩与可估计量

四组均值的8×4哑变量设计满秩4。顺序组减撤药组的向量为 `[0,0,-1,1]`，对设计行空间的残差 `3.14×10^-16`，因此它是观测四组内可估计对比。

另列截距、后期指示、首段、次段和首段×次段的4×5候选设计，秩为4。次段与交互列完全相同。即使暂把NC作为参考时间，该设计也无法拆开次段主效应与历史交互。DMSO时间未知还进一步限制自然漂移解释。这个候选矩阵只是别名关系检查，未作为已验证的生物参数化拟合。完整矩阵随 [R8.json](R8.json) 归档。

## 4. 实测终点与中间态持久性

读出为 `log1p(TPM)`。每方向仅以训练编号所有四组中TPM最大≥1筛选，分别16,577与16,543基因。以测试编号真实顺序终点为目标，比较测试编号72h实测状态持久性、另一编号72h状态、另一编号同顺序终点和测试编号撤药终点。这里没有训练复杂转移模型，持久性只检验实测重启后不传播的基线。

| 训练编号→测试编号 | 实测72h持久性RMSE | 另一编号72h RMSE | 另一编号顺序终点RMSE | 实测撤药终点额外参照RMSE |
|---|---:|---:|---:|---:|
| 1→2 | 0.541449 | 0.543373 | 0.258340 | 0.486913 |
| 2→1 | 0.531368 | 0.532805 | 0.257207 | 0.485974 |
| 两方向等权 | 0.536408 | 0.538089 | 0.257774 | 0.486443 |

同编号早期状态仅比另一编号早期略好，二者都远差于另一编号终点。其差异与“编号配对”关系的因果含义不能由这些字段确定。撤药终点仍与顺序终点有明显表达差。

可估计的同144h对比 `顺序−撤药` 在两个编号的RMS为0.486913、0.485974。另一编号该对比的预测RMSE为0.360807、0.359881，跨编号相关为0.734857、0.735290。因此该既有终点差包含可复现的方向信息。它仍是特定初段条件后的路径对比，不能拆出纯次段效应和初段×次段交互。原始每方向数值、列名、筛选规模与矩阵见 [R8.json](R8.json)。

## 5. 复现与停止边界

```powershell
python -B run.py
```

脚本依赖NumPy、pandas及已有Excel读取引擎。输入文件由NCBI公开补充地址原样下载，根目录为 `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE306nnn/GSE306207/suppl/`，同名文件可直接获取。SOFT通过官方GEO `targ=self` 与 `targ=gsm`、`form=text&view=full`接口保存。R8已完成，不将核验四条记录分别计算为实验轮次。

未取原始测序、未做新的实验条件搜索、未运行SequenTx策略优化。两编号不能替代独立供体，基因不能视为实验重复。没有反向顺序、完整同时间零参考或逐细胞匹配，当前量化的范围为设计可估计性、真实RNA终点对比及实测早期持久性。粘贴稿其他主张的逐项核验见[研究记录](../PASTE-REVIEW.md)。
