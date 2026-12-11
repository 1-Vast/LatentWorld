# 复算入口

授权服务器目录 `/root/autodl-tmp/lcw_conditional_cut_value_20261211`。原始矩阵、逐基因预测、拟合系数和完整中态留在服务器。本地分数按供体、实验系列或培养聚合。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_conditional_cut_value_20261211"
P=/root/miniconda3/bin/python
F="$D/lcw_ap1_branch_memory_20261211"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$F:$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
"$P" -B cut.py "$F/sources/main_source.xlsx" "$F/fish_workbook_audit.json" runs/fish_reproduce
diff -qr runs/primary runs/fish_reproduce
export PYTHONPATH="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
"$P" -B immune.py source/GSE197067_HTSeq_counts.csv.gz runs/rna_reproduce
diff -qr runs/query_primary runs/rna_reproduce
"$P" -B emt.py source runs/emt_reproduce
diff -qr runs/emt_primary runs/emt_reproduce
"$P" -B verify.py runs > runs/verification_reproduce.json
cmp runs/verification.json runs/verification_reproduce.json
sha256sum -c runs/archive.sha256
~~~

最终核验从保存态复算 WM989 的 574 项、供体 RNA 的 1,170 项、真实撤去 RNA 的 424 项，以及另一候选的真实 0 h 文库数量。最大绝对差为 1.78×10⁻¹⁵。培养间分支差、基底投影下界、真实分支及观测更新均保留对应逐折证据。服务器独立重拟合使用相同的初始测量和同一个源文件指纹。[逐项核验](verification.json) · [服务器文件校验](archive.sha256)
