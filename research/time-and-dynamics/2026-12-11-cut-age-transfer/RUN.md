# 授权服务器复算

工作路径为 /root/autodl-tmp/lcw_clock_cut_age_20261211。源工作簿、完整生成元、保存状态与粒度完整的动作预测均保存在服务器。本地只有研究协议、代码、汇总评分和复算。工作簿 SHA-256 固定为 9f40527177b83e44e1af121b358149ba16e9b983a67da7c7c4325bb6500cd4e7。

用于后续标记读出复核的两张公开源表已完成 SHA-256 核验，保存在 raw_preflight/verified。它们没有进入本轮拟合。 [来源计数与哈希](raw_receipt.json)

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
cd "$D/lcw_clock_cut_age_20261211"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
"$P" -B fit.py source/saez_s2.xlsx runs/reproduce
diff -qr runs/final runs/reproduce
"$P" -B fit.py source/saez_s2.xlsx runs/author_reproduce --author-readout
diff -qr runs/author_final runs/author_reproduce
"$P" -B replay.py runs/reproduce > runs/reproduce_verification.json
"$P" -B replay.py runs/author_reproduce > runs/author_reproduce_verification.json
cmp runs/verification.json runs/reproduce_verification.json
cmp runs/author_verification.json runs/author_reproduce_verification.json
sha256sum -c --quiet runs/archive.sha256
~~~

[主读出](scores.json) · [作者右表敏感性](author_scores.json) · [独立复算](verification.json) · [右表复算](author_verification.json) · [服务器文件哈希](archive.sha256)
