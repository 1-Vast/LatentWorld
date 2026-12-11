# 授权服务器复算

远程归档路径为 `/root/autodl-tmp/lcw_withdrawal_memory_20261211`。原始数据、拟合参数、缓存状态和全量预测由归档指纹固定。本地保留源码和汇总。外部工作簿固定在作者提交 `71d3b161068571b4e20d9ab815eaa7662e2b1f27`。基因符号映射是从 [NCBI 人类基因注释档案](https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/) 下载的文件，确切 SHA-256 由源码和归档清单核验。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_withdrawal_memory_20261211"
P=/root/miniconda3/bin/python
G="$D/lcw_conditional_cut_value_20261211/source"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
"$P" -B memory.py "$G" runs/reproduce
diff -qr runs/primary runs/reproduce
"$P" -B external.py "$G" source runs/external_reproduce
diff -qr runs/external runs/external_reproduce
"$P" -B verify.py runs > runs/verification_reproduce.json
cmp runs/verification.json runs/verification_reproduce.json
sha256sum -c runs/archive.sha256
~~~

独立脚本用同一个保存状态及单位间隔矩阵的幂复算任意登记时距，并用真实分支重新计分。NanoString 两维耦合还单独核验了秩一混合矩阵的平方为零以及 6+6 天组合。两套重拟合的所有产物均逐字节一致。2,840 项校验最大差 **2.58×10⁻¹⁴**。[校验回执](verification.json) · [服务器归档校验](archive.sha256)
