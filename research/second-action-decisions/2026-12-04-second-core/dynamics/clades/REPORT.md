# 人脐血家系的三次实测随访

CLADES 原始资料可构建 91 个单条码家系的三时点样本。每个家系输入第 3 天实测 RNA，输出第 3、10、17 天回收细胞在 12 种作者注释状态上的原始整数计数。三个时点都观察到同一条码是本数据集的纳入条件，每个时点对应不同被取走测序的细胞。材料来自一名新生儿，评估的独立留出单位是家系。[CLADES 原始论文](https://doi.org/10.1038/s41467-025-63150-6) · [论文报告摘要](https://api.repository.cam.ac.uk/server/api/core/bitstreams/2018beff-d1b0-4af6-91d2-21a6cc95eee9/content)

| 观察到的对象 | 数量 |
| --- | ---: |
| GEO 表内细胞 | 24,885 |
| 具有明确单条码的细胞 | 14,133 |
| 所有采样日累计的原始家系 | 3,246 |
| 第 3 天有测量的家系 | 2,016 |
| 第 3、10、17 天均有测量的家系 | 91 |
| 起点至少 1 个细胞，两后续时点都至少 2 个细胞的家系 | 54 |
| 三时点均至少 2 个细胞的家系 | 9 |

91 个家系贡献 113、436、1,504 个实测细胞。第 3 天有 75 个家系只测到 1 个细胞，10 个测到 2 个，6 个测到 3 个。第 3、10、17 天分别有 1、50、44 个家系在同一时点观察到多种状态。预测目标解释为通过实验分选后、在相应时点回收的后代分布。第 3 天从 GFP+ 中抽取约三分之二送测，余下继续培养。第 10 天测量 GFP+ GlyA− 的一部分，第 17 天分别取等量的 GFP 高、GFP 中等且 GlyA− 的细胞送测。这些捕获门影响各时期的细胞组成。[原论文 Methods](https://doi.org/10.1038/s41467-025-63150-6)

**数据联接。** 使用 GEO 公布的 `GSE276896_adata_meta.h5ad`。作者的 `obs/clones` 来自每个细胞检出的原始条码编号，`Clone_` 表示无编号。筛选出 `Clone_整数` 后，所有入选细胞均属于 GFP+。使用 `Timepoint` 和作者的细胞注释 `def_lab` 计数。作者另外根据跨时点组成构造的 `Meta clones` 会包含未来信息，整个构建均未读取该列值。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE276896) · [作者建表代码](https://github.com/StatBiomed/clonaltrans/blob/a2d6013e228ee0c90c10c422dcb3364642774c48/demo/CordBlood_Refine/prepare_input.ipynb)

**起点与正式基因表。** 只读取第 3 天对应的 `raw/X`，按正式人类 2,048 基因清单的顺序精确匹配到 1,919 个基因。`raw/X` 存储每细胞先标准化到一万、再取 `log1p` 的表达。以全 21,924 基因反变换后的库和检验单位，每个家系取自身第 3 天细胞的平均表达。保留匹配的正式基因 ID 和基因符号，便于用共同基因评估。另有 129 个正式输入基因在该公开矩阵中无法按名称匹配。

**复现。** 在服务器独立目录按顺序运行 `python prepare.py count`、`python origin.py`、`python verify.py`。脚本核对 NCBI 每一块的 HTTP `Content-Range` 并在远端缓存，大矩阵和结果均留存远端。`clades.npz` 保存 `x[家系,基因]`、`n[家系,时点,注释]`、`unit`、`block`、`biological_block`、`time`（天）、`time_hours`、`labels`、`genes` 与 `gene_id`。`unit` 和用于留出的 `block` 都是原始家系 ID，`biological_block` 保留单一供体。独立复算按细胞行名核对早期表达，并逐个家系、时点、状态重新计数。[逐项回执](verification.json) · [构建统计](audit.json)

固定维度的使用者可以读取 `x_2048`，并须同时传入 `observed_gene_mask` 区分实测与缺失位置。服务器目录为 `/root/autodl-tmp/lcw_second_dynamics.iSPvq3sb/clades/`。本报告核验数据来源与联接，模型性能另按冻结评估记录。
