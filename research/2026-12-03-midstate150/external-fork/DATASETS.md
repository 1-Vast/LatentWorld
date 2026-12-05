# 外部来源与能连接的测量单位

| 来源 | 可连接的原始单位 | 本轮用途 |
| --- | --- | --- |
| Whiting 等，2025，HCT116 和 SW620 | 两条细胞系各自的扩增亲本 → 各首段独立培养瓶 → 同瓶 P4 样本按剂量分孔的 72 小时活性。ENA 有 P1、P4 的物理瓶编号。作者补图 7 的原始工作表还保留同瓶同剂量的六个数值。 | 新外测，剂量间功能响应差；亲本可见范围及后续已观测状态的使用条件见[研究协议](PROTOCOL.md)。[作者论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12181405/) · [原始测序目录](https://www.ebi.ac.uk/ena/browser/view/PRJEB74046) |
| Hoffman 等，2025，A375 活细胞 | 达拉非尼首段前已有图像，8 小时后继续并添加两种不同的第二药。公开 MATLAB 矩阵保留 H2B、CDK2、另一报告通道的细胞轨迹。作者制表脚本跨孔和视野拼接行、按终点轨迹完整性筛选，保存时只写出三个信号矩阵。分裂子代可继承同段祖先轨迹。 | 可研究信号对事件的群体响应。有额外的原始孔、培养批次和谱系键时才能检验跨培养泛化。[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12479168/) · [固定版本的生成代码](https://github.com/tiho9814/matlab_KTR_correction/blob/a251a6edf1c2a81a99dff6f61b1c64adcbaed02c/create_datasets.m) |
| Wiggert 等，2021，双段序贯药物 | 论文报告 46 条真实双段序列，每条 6–10 个平行孔，每孔 36 次成像，72 小时切换。此前可核验的论文含曲线与分散度，当前作者链接的仓库 API 对 `MariusWiggert/DrugScheduleOpt` 返回 404。 | 原始逐孔表的当前可用版本待确认。[作者版论文](https://www.control.utoronto.ca/~mchapman/ACC_2021_Cancer_Modelling.pdf) |
| Maltas 等，2024 年刊，SKMEL28 | 亲本混合物经历连续、停药等方案，文中图 5 有三次独立实验，公开图中部分起点和生长率是方案层的均值。该来源在本项目先前目录中已出现。 | 研究级候选，本轮未据重复编号建立逐瓶配对。[原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10918730/) |
| 附件列出的前期数据 | GSE253739 为不同刺激后的既有面板；GSE260996/GSE261647 的终点 RNA 与实时成像需要按同一生物单位连接；SCP2062/2063 的组合条件数和 GSE306207 的处理臂数，均不能代替独立起始培养数。 | 沿用主项目先期审查；未计入新的 16 个培养瓶。[GSE253739](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE253739) · [GSE260996](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE260996) · [SCP2062](https://singlecell.broadinstitute.org/single_cell/study/SCP2062) · [GSE306207](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306207) |
