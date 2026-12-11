# 非配对数据能给世界模型提供什么

要预测独立起点的未来，数据中最稀缺的是“哪份起始群体与哪份终点来自同一系统”。非配对有两个层次。同一供体同一分期内，可以分别测一批细胞的 RNA 和另一批的 ATAC，这保留了群体对应。把没有共同供体、实验或时间窗的两份图谱合并，只保留了模态各自的分布。即使知道每个分布，也可能有多种连接起点与未来的方式。对潜在机制的判断依赖能区分这些连接的实测证据。

|资料类型|能用于什么|当前实验怎样防止误读|
|---|---|---|
|Census 等大型 RNA 快照库|预训练 RNA 状态，学习个体内的细胞组成|先筛查 donor、assay、采样时刻和重复来源。只凭同一细胞类型不能构造同一系统的两次测量。[Census 官方 FAQ](https://chanzuckerberg.github.io/cellxgene-census/cellxgene_census_docsite_FAQ.html)|
|Cuomo、Jerber 的人源群体时间序列|在同一培养历史内连接不同时间的群体，分别测起点重建、真中点重启和开环未来|按独立培养实验或供体划分。逐次破坏性测序观测到的是同一系统中的不同细胞。[项目的历史划分与时间表](../../time-and-dynamics/2026-12-02-time-model/SURVEY.md)|
|WOT 密集时间序列|删掉训练参考中的中间日，检验潜时间能否挽回真实未来预测|留出制备编号并单列三个培养条件。条件共用研究背景，不能据三条曲线声称跨研究迁移。[GSE115943](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115943)|
|果蝇胚胎 RNA 和 ATAC 独立测量|在共有时间窗评估生物结构对应能否胜过乱序图|同窗的两份 RNA 文库共用 ATAC。绝对表达与文库间差异分别评分。[原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9371440/)|
|人 CD34+ 供体分期 multiome|把核条码分开，用供体和日期匹配独立细胞，检验源群体特异 ATAC 的增量|四供体三个共同日期。开发平台相同，结果只覆盖这种模拟非配对。[GSE305370](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE305370)|
|同一前处理的供体分支、可追踪姐妹克隆|在共同起点和相同末端时间下测两条真实路径的 RNA 差|前者的无处理样本采于末端，后者只有少量克隆有双臂中态。分别验证平均响应与中态复用。[供体样本记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM2685911) · [谱系数据说明](https://github.com/AllonKleinLab/paper-data/blob/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation/README.md)|

## 数学约束怎样落到可检验的预测

**时间。** DynaVelo 以同核 RNA 和 motif 可及性推断 Beta 潜时间，再将隐状态沿共享 ODE 积分到该位置。静态测序没有给出细胞实际经历的时长。此处沿用“从状态估计相对位置、用额外信息定方向”的思想。预测只读取当下可得的 RNA，已知实际间隔另行输入。训练窗内插检验对照最近阶段和仅看间隔，明确何时需要连续位置。该实现未照搬或复训 DynaVelo 的多模态变分 ODE。[DynaVelo](https://www.nature.com/articles/s41587-026-03348-1) · [项目的推导与十轮时间实验](../../time-and-dynamics/2026-12-02-time-model/REPORT.md)

**生物结构。** GLUE 说明，基因与峰之间的已知近邻关系可约束非配对嵌入。Celcomen 通过显式空间关系分解胞内和胞间作用，其邻居信息依赖空间坐标。对于本轮的解离样本，可以做的是保留同层级数据条件，比较一张生物对应图与保持度数的随机图，再测实测未来。图能改善对齐或胜过随机图，仍须单独比较仅用 RNA 的预测。此处没有空间邻接的观测，三组实验均未辨识空间因果网络。[GLUE](https://doi.org/10.1038/s41587-022-01284-4) · [Celcomen](https://www.nature.com/articles/s41467-026-69856-5)

**群体表示与时间配对。** scTIE 使用时间点间的运输对应并利用同细胞模态对齐；scMultiNODE 将不同测量对齐后拟合时间动态。COATI 的 2026 年预印本允许跨模态对应随时间变化。这些方法提供对齐与重建候选。应在与起点、观察时长及动作信息相同的直接预测器上检验增量。本轮通过留出真实未来、同条件错换中态和跨供体错换 ATAC 检验这些概念，未与上述软件逐一重训排名。[scTIE](https://pmc.ncbi.nlm.nih.gov/articles/PMC10903952/) · [scMultiNODE](https://pmc.ncbi.nlm.nih.gov/articles/PMC11565911/) · [COATI 预印本](https://arxiv.org/abs/2611.08853)
