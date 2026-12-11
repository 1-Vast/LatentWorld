# 授权服务器复算

归档在 /root/autodl-tmp/lcw_residence_route_20261211。原始流式和 RNA、拟合权重、完整预测与本次追加下载的六月原表保存在服务器。六月的 14 个文件已逐一核对 Figshare 官方大小和 MD5。原 DLA 和 RNA 来源由既有固定哈希复用。

~~~bash
set -eu
D=/root/autodl-tmp
F="$D/lcw_landscape_finite_horizon_20261211"
P=/root/miniconda3/bin/python
cd "$D/lcw_residence_route_20261211"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$F:$D/lcw_withdrawal_memory_20261211:$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
"$P" -B fit.py "$F/source/figshare" runs/reproduce
diff -qr runs/main runs/reproduce
"$P" -B replay.py runs/reproduce > runs/reproduce_verification.json
cmp runs/verification.json runs/reproduce_verification.json
"$P" -B rna.py "$D/lcw_conditional_cut_value_20261211/source" runs/rna_reproduce
diff -qr runs/rna_final runs/rna_reproduce
"$P" -B rna_replay.py runs/rna_reproduce > runs/rna_reproduce_verification.json
cmp runs/rna_verification_final.json runs/rna_reproduce_verification.json
"$P" -B june.py "$F/source/figshare" june runs/reproduce runs/june_reproduce
diff -qr runs/june runs/june_reproduce
"$P" -B june_replay.py runs/june_reproduce > runs/june_reproduce_verification.json
cmp runs/june_verification.json runs/june_reproduce_verification.json
sha256sum -c --quiet runs/archive.sha256
~~~

[两日 DLA](scores.json) · [六月文件清单](june_manifest.json) · [外部实验](june_scores.json) · [同日龄 RNA](rna_scores.json) · [远程哈希](archive.sha256)
