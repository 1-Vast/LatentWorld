# 复核和重放

以下命令从本研究目录运行。GPU 训练用 Python 3.10.8、PyTorch 2.1.2+cu118、NumPy 1.26.4、SciPy 1.11.4、scikit-learn 1.3.2。药筛另用 RDKit 和 threadpoolctl。作者原始 MIX-Seq ZIP 的再提取脚本用 Python ≥3.11、pandas、SciPy、openpyxl、rdata。使用仓库中的小聚合包，可直接进入训练。`screen/server/` 与 `dynamics/results/` 保存新服务器返回的正式预测。

## 按已有预测复核

```bash
python -B dynamics/run.py --verify dynamics/results/cuomo_scores.json dynamics/results/jerber_scores.json
python -B dynamics/gse306207.py --verify dynamics/results/gse306207_scores.json
python -B dynamics/pca_complement.py --verify dynamics/results/pca_complement_scores.json
python -B dynamics/mixseq_transfer.py --verify dynamics/results/mixseq_transfer_scores.json
python -B screen/verify.py
```

药筛复核只依赖 NumPy。它重新连接原始聚合包的功能标签，核查每折未见药物及完整候选，分别计算七药的细胞系排序和六药的药物排序。六药部分同时核查并列、全样本与有分辨力子集的宏平均、两个功能预算、补回平均位移的对照、各折首选的细胞差异，以及交互模型穷举重配的期望。 [逐条评分](screen/server/functional-predictions.npz) · [冷启动药物分数](screen/server/predictions.npz)

## 从研究输入重新拟合

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
JERBER=../2026-12-01-partial-observation/intervals/jerber_means.npz
python -B dynamics/run.py --cuomo inputs/cuomo.npz --jerber "$JERBER" --device cuda --epochs 240 --out replay
python -B dynamics/restart_control.py --cuomo inputs/cuomo.npz --receipt replay/cuomo_scores.json --device cuda --out replay
python -B dynamics/gse306207.py --panel dynamics/gse306207_panel.npz --out replay
python -B dynamics/pca_complement.py --cuomo inputs/cuomo.npz --jerber "$JERBER" --gse306207 dynamics/gse306207_panel.npz --out replay
python -B dynamics/mixseq_transfer.py --panel dynamics/mixseq_transfer_panel.npz --out replay
python -B screen/run.py --data evidence/mixseq-expt10.npz
python -B screen/functional.py
python -B screen/complement.py
python -B screen/interaction.py
```

`replay/` 接收新动力学输出。药筛脚本在 `screen/` 下写入重算结果。服务器哈希表采用当时的 Linux 运行位置，其中 `inputs/jerber.npz` 对应上面 `$JERBER` 的同字节版本，`screen/` 中的正式结果对应本归档的 `screen/server/`。NPZ 的内部 ZIP 元数据可能随重算而变化，科学复算应比较数组与得分。 [原始服务器指纹](server/server-sha256.txt)

## 数据来源和条件匹配

| 资源 | 本研究使用的内容 | 原始来源 |
|---|---|---|
| Cuomo | 94 个群体的四阶段母面板，正式留出仅使用达到计数门槛的完整历史；聚合包含源文件名和 SHA-256 | [原始研究](https://doi.org/10.1038/s41467-020-14457-z) |
| Jerber | 250 个群体的三阶段母面板。训练及留出范围见协议；复用已发布的同字节聚合包 | [原始研究](https://doi.org/10.1038/s41588-021-00801-6) · [项目聚合输入](../2026-12-01-partial-observation/intervals/jerber_means.npz) |
| GSE306207 | 八列官方 TPM 的便携打包、原工作簿及 SOFT 哈希 | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306207) · [打包脚本](dynamics/prepare_gse306207.py) |
| MIX-Seq | 作者 2,257,978,361 字节 ZIP 中实验 10 的药后与同期 DMSO、药敏键和剂量。先固定 64 个基因，再计算群体均值 | [作者归档](https://figshare.com/articles/dataset/MIX-seq_data/10298696) · [代码](evidence/prepare_mixseq.py) · [回执](evidence/mixseq-receipt.json) |
| PRISM Repurposing 19Q4 v4 | 共同剂量 HTS 的功能终点。功能矩阵根据处理注释的 `column_name` 选列，用细胞注释的 `row_name` 关联 DepMap ID | [Broad 发布](https://doi.org/10.6084/m9.figshare.9393293.v4) · [结构对应与源文件 SHA-256](screen/functional-data.json) |

从 PRISM 官方元数据逐项核对过字节数与 MD5。符合主分析的 91 个细胞系在注释中各只有一条对应记录，STR 核验标志均为真。下表保留从官方记录选择文件所需的信息。 [官方元数据](https://api.figshare.com/v2/articles/9393293)

| Figshare 文件 ID | 文件 | 字节 | MD5 |
|---:|---|---:|---|
| 20237700 | primary-screen-readme.txt | 5,919 | `0cb01777a60e7bacee187d85159d279e` |
| 20237709 | primary-screen-replicate-collapsed-logfold-change.csv | 41,254,209 | `47ee90bbca457ed07c238f1803018033` |
| 20237715 | primary-screen-replicate-collapsed-treatment-info.csv | 1,185,606 | `ec1da11ef0710944269cdd783b5bd341` |
| 20237718 | primary-screen-cell-line-info.csv | 46,849 | `580b9f0b5118d44f473ffa4efac7e0c2` |

如需从原始数据重建药筛小包，将上述四个 PRISM 文件放入项目的 `datatset/PRISM-19Q4/`。从本研究目录运行以下两条命令。基因和化学身份见对应的回执。 [七药结构和 PubChem 来源](screen/chemistry.json)

```bash
python -B evidence/prepare_mixseq.py /path/to/10298696.zip
python -B screen/prepare_functional.py
```
