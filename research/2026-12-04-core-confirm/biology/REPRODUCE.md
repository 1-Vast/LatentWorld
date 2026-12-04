# 在授权服务器复算

工作目录是 `/root/autodl-tmp/lcw_clone_concordance.H7I4lZ9r`。Python 是 `/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python`，使用 NumPy、SciPy 和 h5py。以下命令从该工作目录执行。完整预测、训练矩阵、谱系标签和模型状态保存于服务器。单线程计算足够。

```sh
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" forecast.py
"$P" triples.py
"$P" libraries.py
"$P" verify.py
"$P" label_audit.py
"$P" sensitivity.py
```

训练的血细胞输入来自原始项目归档 `/root/autodl-tmp/lcw_origin_information50_20261203/panels`。原始 LARRY 元数据及克隆矩阵在 `/root/autodl-tmp/lcw_three_tests_20261202a/larry-source`，CellTag-multi 造血 RNA、克隆映射在 `/root/autodl-tmp/lcw_origin_information50_20261203/raw`。第 5 日的两个 CellTag 样本是作者另行铺板的技术重复，见论文图 2。各研究的 `x` 都只取早期观测。原始文件复核由 `verify.py` 完成。

重编程实验使用 GSE216521 的第 3 日 RNA 样本 GSM6675617–GSM6675625。GEO SOFT 派生的九个 HTTPS 文件 URL 位于 `reprogramming/urls.txt`，对合并原始矩阵使用 `reprogramming/complete/`。`reprogramming/raw/` 含早期低速传输时的部分接收文件，训练程序仅读取 `complete/` 的完整 HDF5。末端类别及谱系标签采用作者仓库的 `clone_tables/b4.rna&atac.r1&2_master_rev1_annotated.csv`；仓库修订为 `dc6da79353c59ec4947dea3ddfcda7c53d9cc85e`。程序不使用克隆表中随行存储的晚期频率、主导命运及其百分比作为输入。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE216521) · [源代码与克隆表](https://github.com/morris-lab/CellTag-multi-2023/tree/dc6da79353c59ec4947dea3ddfcda7c53d9cc85e)

```sh
"$P" fetch.py
"$P" reprogram.py
"$P" transfer.py
```

复跑审计已经保存在远端 `replay/`。复算从训练端重新拟合，不复用预测。研究中的独立单位始终以克隆、培养或研究分别注明，预测数组仅用于校核计算。
