# RNA 和 motif 的证据对照

DynaVelo 作者在约 2,700 个留出细胞中报告，**RNA＋motif 对 scVelo 方向参考的平均余弦为 0.7070，RNA-only 为 0.6714，差 0.0356**。另在公开的 26,760 个野生型细胞上实算，motif-only 读出同一时点的作者注释时，留一样本的平衡准确率为 **0.8671–0.8771**。两项检查的评价目标不同，公开数据仍缺同一细胞、同一目标和同一拆分上的三模态结果。 [原研究补充图 S5b][supplement] · [输入数据版本][figshare] · [运行回执](results.json)

## 作者的双模态对照

| 模型 | 同一评价目标 | 图 S5b 平均值 |
|---|---|---:|
| RNA-only DynaVelo | 逐细胞预测 RNA 速度与 scVelo 参考速度的余弦相似度 | 0.6714 |
| RNA＋motif DynaVelo | 同上 | 0.7070 |

补充 PDF 第 9 页图 S5b 的两个坐标轴都明确标为余弦相似度，图面给出四位小数和作者报告的 Wilcoxon p 值 2.18×10⁻¹⁵⁵。第 4 页结尾称数值为 mean Pearson correlation，但同段在前面定义了逐细胞余弦。这里依据图中横、纵轴和计算描述采用“平均余弦”。scVelo 参考由快照的剪接信息及模型估计，测到的是与该参考方向的一致性。图中没有逐细胞实测的未来位移，也无法由显著性恢复按生物样本的误差条。S5a 给出细胞阶段和潜时间的定性对照，未发表三路分类准确率。 [补充说明第 4 页、图 S5 第 9 页][supplement] · [scVelo 代理构建][scvelo]

## 公开数据能支持哪些复算

| 一手来源 | 实际核对 | 对同目标三路对照的含义 |
|---|---|---|
| 作者 figshare v1 | 清单含 CtcfWT29、Arid1aWTC3、Arid1aWTD3 的 motif 矩阵。其余三件 RNA 文件分别属于 Arid1aHetM3、Arid1aHomoC2、Arid1aHomoM1。 | 野生型 RNA 输入无法从这版清单与相应 motif 匹配。 |
| 作者固定源码 | 可查模型、演示、部分检查点和潜时间表。潜时间表只含细胞标识和模型预测的排名。 | 没有找到 S5b 的逐细胞余弦、拆分键、同细胞参考速度或 WT RNA 输入。 |
| 论文提供的 GEO 文件清单 | 较早 WT 样本只有 ATAC fragments 和索引条目；新 WT5、WT14 有 10x 过滤矩阵，文件分别为 207,686,486 和 254,085,445 字节，样本与这里三份 motif 矩阵不同。未下载这些载荷。 | 新 WT 的计数与公开旧 WT motif 无法按同细胞配对。GEO 清单没有对应的最终 motif、scVelo 代理和作者 S5 拆分。 |

[figshare 文件元数据][figshare-api] · [固定源码树][revision] · [GSE237990 文件清单][geo-old] · [GSE334370 文件清单][geo-new]

## 野生型 motif 的当前状态读出

三份作者预处理的 WT 文件提供 `X`、`layers/deviations` 和 `obs/final.celltype`。以 `final.celltype` 为同一时点的现有注释，每次留出一个 WT 制备样本。模型仅读取共同的 160 个 motif 列，训练样本拟合标准化与带类别平衡权重的逻辑回归，固定 `C=1`。五类分别为 Centroblast、Centrocyte、Plasmablast、Prememory、Transitioning，每一类在三折训练和留出样本中均有覆盖。分类保留全部细胞。基线用训练样本中占比最高的标签。 [复算脚本](check.py) · [数据版本][figshare]

| 留出 WT 样本 | 训练／留出细胞 | 多数基线平衡准确率 | `X` 准确率 | `X` 平衡准确率 | `X` 宏 F1 | `deviations` 平衡准确率 |
|---|---:|---:|---:|---:|---:|---:|
| CtcfWT29 | 19,594／7,166 | 0.2000 | 0.8120 | 0.8671 | 0.8135 | 0.8672 |
| Arid1aWTC3 | 16,509／10,251 | 0.2000 | 0.8276 | 0.8771 | 0.8395 | 0.8765 |
| Arid1aWTD3 | 17,417／9,343 | 0.2000 | 0.8334 | 0.8766 | 0.8149 | 0.8776 |

运行 `python -B check.py` 可获取三个指定的预处理 motif 文件，按 figshare MD5 校验后写入各折混淆矩阵、标签计数和评分。分类器只读取矩阵并用作者标签拟合。复算以样本为评价单位，数据范围为这三个 WT 样本。 [运行回执](results.json)

模型留出步骤与上游输入构建的边界不同。Methods 的 motif 筛选使用 RNA 与 motif 的相关性，作者还从 ATAC 近邻平滑 motif。这里按原样使用作者处理文件，并未从训练样本重新筛选 motif 和构建近邻。结果表示作者发布表示上的注释复现，无法单独估计原始 ATAC 相对 RNA 的独立信息，也不回答后续状态是否可预测。 [作者 motif 构建][motif-method]

[supplement]: https://static-content.springer.com/esm/art:10.1038%2Fs41587-026-03348-1/MediaObjects/41587_2026_3348_MOESM1_ESM.pdf
[figshare]: https://doi.org/10.6084/m9.figshare.29169602.v1
[figshare-api]: https://api.figshare.com/v2/articles/29169602
[revision]: https://github.com/karbalayghareh/DynaVelo/tree/0503dc0673fc206b5f3e1b2f426bb26b65440c16
[scvelo]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec21
[motif-method]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec18
[geo-old]: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE237nnn/GSE237990/suppl/filelist.txt
[geo-new]: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE334nnn/GSE334370/suppl/filelist.txt
