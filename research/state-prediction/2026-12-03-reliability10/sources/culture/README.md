# 人原代细胞脂肪诱导跨研究面板

本轮正式外测冻结为 **4 个 GEO 研究**，包含 38 个样本和 11,064 个共有基因。FANTOM5 仅作为下一批独立复验数据，包含额外 9 个库，当前正式结果未使用。

每项研究贡献一条群体表达轨迹。输出以实际采样的 0、24、48 小时对齐。同一研究内的重复仅用于估计该研究的平均状态与同时间点差异。不同日期采收的培养物各自裂解，样本编号不能据此连接成独立孔的纵向轨迹。

| 研究 | 供体及细胞来源 | 0 / 24 / 48 小时样本数 | 重复层级与培养差异 | 证据 |
|---|---|---|---|---|
| GSE20697 | 一名33岁女性，BMI 32.96，腹部抽脂取得原代脂肪基质细胞 | 2 / 1 / 2 | 同一样本的技术杂交重复。24小时第二次杂交失败。含 BMP4、FGF扩增与成脂诱导 | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20697) |
| GSE80614 | 一名19岁男性，骨髓原代间充质基质细胞 | 3 / 3 / 3 | 每份 RNA 独立合并三个孔，三个样本为三组生物重复。只取标为 AD 的基线与成脂组。培养体系含吲哚美辛、IBMX 和地塞米松 | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE80614)；[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5390132/) |
| GSE84500 | Lonza正常骨髓 hMSC。论文列出三名供体 5F0138、6F4085、7F3458，缺少逐芯片对应关系 | 6 / 3 / 3 | 微阵列实验按条件和时点设三个独立生物重复，0小时六个样本。采用 BMP2+IBMX、无 TGFβ 的 BI 成脂诱导组。该体系可同时形成成脂和成骨亚群。重复差异可能含供体效应 | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84500)；[论文方法及混合分化证据](https://link.springer.com/article/10.1186/s13287-016-0375-3) |
| GSE249195 | 原代皮下白色前脂肪细胞，Zen-Bio L120116E。一名52岁女性，BMI 26.5；年龄和BMI由同一供货批号的论文交叉核对 | 4 / 4 / 4 | 每个时点四个同遗传背景培养孔。使用 PromoCell 分化液，24、48小时都在第一次换液前采收 | [GEO 样本及批号](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7928049)；[批号与供体](https://pmc.ncbi.nlm.nih.gov/articles/PMC8327600/) |
| FANTOM5_hASC | 一名16岁男性，BMI 24，皮下白脂肪来源的原代 hASC | 3 / 3 / 3 | 每个时点三个独立培养孔，后续分别处理。采用 FANTOM5 基因级 CAGE 计数。本面板采用论文 hASC 队列，其余四名 PreAd 供体的取样日程不符合 | [论文方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC5860264/)；[发布方基因级矩阵](https://fantom.gsc.riken.jp/5/datafiles/latest/extra/gene_level_expression/) |

**可解释范围。** 以前四项形成四研究 GEO 面板，加入 FANTOM5 后为五研究探索面板。后者 47 个实测样本、10,067 个共有基因、5 个独立研究单元，其中四个有真实 24 小时重复。GSE20697 可以作为独立终点预测测试单位，24小时单次测量不能独立估计该时点噪声。研究间同时改变组织来源、供体、诱导培养体系及实验平台，GSE84500 还存在混合谱系终点，留一研究结果评价这些差异的共同影响。本面板的培养细胞没有感染或遗传改造，供体年龄、BMI 和原始组织有实质差异。

**变换与审计。** 基因符号取平台注释的单一映射，多个探针以中位数合并。基因交集仅使用注释与矩阵行名，没有按48小时变化筛选。每个样本独立在共有基因内取平均并列秩并线性缩放到 [0,1]。x 为同研究、同时间点的重复平均，rep 保留原实体样本并以 NaN 填充空槽。rep_native、x_native 保留各自平台的表达尺度，GSE20697 取 log2，GSE80614 与 GSE84500 使用已发布的 VST/RMA 值，GSE249195 和 FANTOM5 用 log2(1+每百万计数)。四研究版在 11,064 个共有基因上独立排序。公开微阵列的原作者已按全系列样本进行标准化，当前分析采用其发布的预处理值。

## 样本清单和复现

- [本轮四研究 GSM 表](human_adipogenesis_samples.tsv) 与 [冻结文件校验](human_adipogenesis_audit.json) 对应 human_adipogenesis.npz。
- [下一批 FANTOM5 独立样本](fantom5_next_batch_samples.tsv) 列出所有 9 个库 ID、原始表达列与样本链接。四研究加 FANTOM5 的准备版本对应 [47 库样本表](human_adipogenesis_fantom_samples.tsv) 与 [校验记录](human_adipogenesis_fantom_audit.json)。该版本在 10,067 个共用基因上重新计算全部样本的秩。下节给出这批库与四研究冻结尺度的兼容性复验。
- [输入下载清单](input_sources.tsv) 列出每个发布方 URL、文件相对名、字节数及本地 SHA-256。八个冻结输入按 scope=frozen_4_studies 筛选，另一个 next_batch 输入用于复验。NCBI Gene 当前表会随发布更新，精确重建需核对缓存校验值。
- 从含 data/culture 目录的工作目录运行 [四研究准备程序](build_human_adipogenesis.py)，将清单中 input 文件按 file 列保存到 data/culture。可通过环境变量 LCW_CULTURE_DATA 替换该目录。运行程序需要 Python、NumPy 和 pandas，NPZ 写入同一数据目录。运行 [FANTOM5 准备程序](build_fantom_extension.py) 可单独生成 human_adipogenesis_fantom.npz。两程序都在脚本旁生成小型审计文件和样本表。

## 单研究前瞻复验结果

对原四折 temporal 权重、基因与开发期岭配置实行逐折审计。FANTOM5 有 10,067 个同名基因，原训练排名全集有 11,064 个。四折分别直接缺少 2、2、2、3 个所选特征；结合 NCBI Gene 别名和 hg19 GENCODE v19 转录本注释、允许歧义映射作宽松覆盖上界后，各折仍未找到任何候选的特征数为 0、1、1、0。即便采用这项宽松筛查，全排名全集仍有 402 个基因缺少候选，其余分位数取决于这些基因的实测表达。没有一个折能在冻结尺度上计分。外部研究数为 1，可评分折为 0，各方法 RMSE 及宏均值均不可估。

[预先锁定的规则](FANTOM5_PROTOCOL.md)、[四折基因覆盖和岭配置](fantom5_prospective_folds.tsv)、[冻结模型及输入文件校验值](fantom5_prospective_audit.json) 和 [独立审计程序](assess_fantom_frozen.py) 均随目录提供。审计只读 FANTOM 表的基因标识列。额外下载 [UCSC hg19 GENCODE v19 属性表](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/wgEncodeGencodeAttrsV19.txt.gz)，在数据目录中保存为 hg19_gencode_v19_attrs.txt.gz。输入列定义见 [UCSC 表结构](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/wgEncodeGencodeAttrsV19.sql)。

在本目录运行以下命令，data/culture 指向包含上述输入和冻结四研究 NPZ 的目录。模型存档由本研究的发布目录提供。

```sh
python assess_fantom_frozen.py --data data/culture --bundle ../../frozen-runs.tar.gz --out .
```
