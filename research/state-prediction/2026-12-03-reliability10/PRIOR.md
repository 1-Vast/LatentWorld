# 重复测量、可靠性与公平控制：定向方法学核验

日期：2026-12-03。范围：只做方法学原文核验与方案交接；未训练、未运行分析、未动 Git。使用 lit-survey 定向流程，继承当前代理配置；未声称切换模型。以下模型与试验建议为本次推导，不是已验证的新方法。

## 首要推荐

先明确估计对象，再估可靠性。推荐主对象为“给定 cell type 的供体配对处理效应”，重复单位是 donor × condition × 独立培养/样本的 pseudobulk；同一 RNA 的重测或同一培养内细胞分半，只覆盖其下游技术/抽样误差。若没有独立培养重复，不把残差称为纯技术噪声，也不宣称已分开培养变异与供体特异响应。

最小可审查方案是：训练侧估计并冻结基因/模块的可重复效应比例，对损失做有界加权；与使用完全相同数据的未加权强直接模型和 matched-shuffle 权重模型比较。此路线属于经典异方差/方差成分方法的应用；单凭“重复估可靠性再加权”不足以构成新颖性。

## 已核验原始来源及适用边界

| 来源 | 实际阅读范围、原文证据 | 本任务用途与限制 |
|---|---|---|
| Hoffman & Schadt 2016, variancePartition, DOI 10.1186/s12859-016-1323-z | [PMC全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5123296/)，Implementation、measurement error、varying coefficient sections。基因级线性混合模型分解多层元数据相关方差；可纳入 voom observation precision weights。 | 最直接方差成分先例。模型相关性不是因果解释；缺少交叉/嵌套重复或设计混杂时，不能从算法得到不可识别的分量。 |
| Law et al. 2014, voom, DOI 10.1186/gb-2014-15-2-r29 | [出版社全文](https://link.springer.com/article/10.1186/gb-2014-15-2-r29)，mean–variance relationship、weights、limma sections。对 logCPM 建均值—方差趋势，产生 observation-level 精度权重；limma 借基因间信息稳定推断。 | 强经典对照。权重刻画给定设计下精度；不自动判别培养与供体生物差异。表达均值相关精度必须被 matched-shuffle 控制。 |
| Love et al. 2014, DESeq2, DOI 10.1186/s13059-014-0550-8 | [出版社全文](https://link.springer.com/article/10.1186/s13059-014-0550-8)，Model/normalization、dispersion、shrinkage sections。负二项 GLM，均值由 size factor 与设计矩阵决定，跨基因收缩 dispersion。 | 基于计数的经典对照；NB dispersion 含超 Poisson 变异，不能据其名字认作独立技术噪声。配对 donor 可放设计矩阵，复杂随机斜率不是该原始 GLM 的自动输出。 |
| Squair et al. 2021, DOI 10.1038/s41467-021-25960-2 | [PMC全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479118/)、[出版社](https://www.nature.com/articles/s41467-021-25960-2)。核对 biological-replicate aggregation、random-control simulations/real controls 方法；14 个至少六个对照样本的数据集随机分组检验假阳性。 | 忽略生物重复的细胞级推断可严重产生假发现；支持样本级 pseudobulk/相关性建模。该论文是 DE 证据，不直接证明预测模型可靠性加权一定获益。 |
| Walther et al. 2016, DOI 10.1016/j.neuroimage.2015.12.012 | [作者公开PDF](https://diedrichsenlab.org/pubs/Walther_Neuroimage_2016.pdf)，Materials and methods/Crossvalidation。公开版标 UNCORRECTED PROOF。独立分区的交叉验证距离去除普通平方距离的噪声正偏。 | 可迁移交叉内积估计原则；原任务为 fMRI，不是 RNA 验证。独立、零均值误差与固定/独立估计的度量矩阵是关键条件。 |
| Keogh et al. 2020, STRATOS Part 1/2 | [Part 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7450672/)、[Part 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7272296/)，classical-error、calibration 与 continuous-outcome sections。 | 输入经典测量误差可导致回归衰减；独立零均值输出误差在线性回归中增加不确定度，通常不使斜率有偏。不能把“标签噪声”一概解释成输入的 errors-in-variables。 |

## 哪一种重复能识别哪一种变异

下表是设计可识别性推导；所有效应均限定归一化与尺度。

| 重复设计 | 可以估计 | 不能单独区分 |
|---|---|---|
| 同一 library 重测 reads/lane | 测序抽样/部分 lane 差异 | 提取、建库、培养、供体响应 |
| 同 RNA 独立建库 | 建库及下游技术变化 | 培养与提取前变化 |
| 同培养细胞随机分半 pseudobulk | 有限细胞抽样、部分捕获/计数变化 | 独立培养变化；共享批次偏差 |
| 同 donor 同条件独立培养 | 培养+其后测量的总变化 | 无技术重复时二者分离 |
| 同 donor 多条件、各条件培养重复 | 配对处理效应及 donor×condition 异质性（需多个 donor） | donor 与 batch 完全重合时二者分离 |

推荐表达到基因 g 的层级模型：

`y[g,d,c,k,t] = μ[g] + β[g,c] + a[g,d] + u[g,d,c] + v[g,d,c,k] + b[g,batch] + e[g,d,c,k,t]`。

d=供体，c=条件，k=独立培养，t=技术重复；a 为供体基线，u 为供体特异条件响应，v 为培养差异，e 为所观测技术重复层残差。β 作为固定效应时不能直接把其方差当随机成分 ICC；跨预定义条件的效应能量需要单独定义。技术缺失时 v 与 e 合并并据实命名。样本数不足时减少模型层级，不以每基因不稳定拟合填满分量。

标准随机截距 `y_ir=μ+s_i+ε_ir` 下，单测量 ICC=`σs²/(σs²+σε²)`；m 个独立同方差重复均值可靠性=`σs²/(σs²+σε²/m)`。这里 s_i 必须和目标一致：若 s 是 donor 基线，所得高 ICC 不保证处理效应可重复。对群体平均响应，donor×condition 是抽样不确定度；对个体化预测它是希望保留的生物信号，不能一律作为噪声降权。

## 配对效应的噪声与交叉内积

令 `δ̂_A=δ+ε_A`、`δ̂_B=δ+ε_B` 为相同目标的两个独立重复处理—对照差。若 Eε=0 且交叉误差协方差为零，则本次直接推导：

`E[δ̂_Aᵀ W δ̂_B] = δᵀ W δ`。

W 必须预先固定，或由独立训练数据估计；最小方案用固定对角 W/单位阵。可以用所有不重叠重复对的交叉积均值估信号能量，并用重复差估测量方差；无需先拟高维逆协方差。

关键限制：A/B 共享同一 control 时，二者都含 `−ε_control`，交叉积额外包含 control 噪声能量；共享 batch 同样破坏独立性。应分开 treatment 和 control 两端的独立重复，或显式建模该协方差。跨 donor 交叉乘积估群体平均共有响应；同 donor 独立培养交叉积保留该 donor 真响应，两者不是同一 estimand。负的交叉积是低信噪比下合法估计，不应在无偏性检验前截零；用于训练的可靠性可按预注册规则收缩/截断，但该操作会引入偏差。Pearson/余弦的分母是随机量，不能把上述无偏性直接搬给它们。

## 冻结训练侧可靠性调整方案

1. 先按独立 donor/培养划分 train/validation/test；归一化参数、基因选择、模块定义、方差收缩、权重上下界都只用 train。validation 只用于模型/预注册少量超参数选择；test 不决定可靠性，也不选择汇报基因。
2. 对训练 pseudobulk 的配对效应估“目标信号方差/能量” S_g 与训练目标均值的误差 N_g。若独立重复不足，退回均值—方差精度权重并明确它是 voom 类基线，不假称技术分解。基因级估计太稀疏时先给固定模块或表达分箱级权重。
3. 固定 `r_g = shrink(S_g)/(shrink(S_g)+shrink(N_g))`，再按训练规则有界并归一化均值为1。主候选只改 `Σ_g r_g·loss_g`，不同时更改标签、架构和数据。保留原始未加权预测、原尺度全基因评价，避免加权指标自证成功。S 的负估计处理与缺失值规则事先写清。
4. 若要做输入 error correction，另列为独立候选：需明确经典输入误差模型和重复校准集；不把可靠性乘输入或除系数当通用神经网络 EIV 解法。

## 强直接同数据控制

必须保证所有主模型看到同样的 RNA 重复、条件、donor 元数据、表达归一化与训练目标。至少保留：

- 原任务强直接模型：同架构、同重复聚合目标、同调参次数、未加权 loss。
- 经典异方差控制：仅训练侧 mean–variance/voom 类精度权重；用于检验重复信息是否超过“低表达更噪”的常识。
- 简单收缩/线性直接预测：使用相同 pseudobulk 及 covariates 的 ridge 或适当计数/线性模型，不给新方案额外数据。
- 若新模型以所有重复独立训练，则直接基线也须获得所有重复；另做双方均只见平均值的比较。重复数带来的数据优势不能算可靠性机制收益。

## Matched-shuffle 控制与成败标准

在训练基因内按平均表达、检测率/零比例、基础效应幅度及重复数进行预定义粗分箱，在箱内置换可靠性权重；保持权重分布、总权重、训练随机种子和优化预算一致。若模块为单位，应以模块为单位打乱并匹配模块大小；不破坏模块后再声称模块机制失败。预定义多个 shuffle seeds，比较真实权重收益是否超过 shuffle 分布。分箱不能过细到无可置换对象，记录匹配质量与未匹配条目。

主证据为 held-out donor/独立培养上预定的全基因未加权效应误差与效应相关性，以及分可靠性层的校准；区间按 donor/独立实验 bootstrap，不按细胞 bootstrap。必须同时胜过同数据直接模型和 matched-shuffle，并排除只因均值/检测率匹配不充分造成收益。仅训练 loss 或加权 test 分数提高、仅随机细胞划分提高、或真实权重不优于 matched-shuffle，均不足以支持机制。

## 检索记录与停止依据

三轮定向核验：① voom/variancePartition/pseudoreplication；② DESeq2/crossvalidated distance 原文；③ measurement error 与 Squair PMC 恢复。Nature 页面部分 open 返回 Internal Error，转用同文 PMC 与公开搜索可读 Methods；voom PMC 出现 reCAPTCHA，改用出版社合法全文。Walther 为作者公开 proof，版本已标。没有下载数据或代码；未声称完成全文逐页精读、数据可运行性或实验验证。已覆盖委托要求的经典方法和主要可识别性限制，停止扩展，不做完整领域综述。
