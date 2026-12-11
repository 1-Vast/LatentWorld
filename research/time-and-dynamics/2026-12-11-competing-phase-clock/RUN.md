# 授权服务器复算

远程目录为 /root/autodl-tmp/lcw_competing_phase_clock_20261211。原始工作簿沿用先前已授权的只读 AU565 归档。完整状态、概率核、拟合参数和逐细胞预测留在服务器。本地归档只含脚本、逐重复评分、来源凭据和复算摘要。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
cd "$D/lcw_competing_phase_clock_20261211"
export PYTHONPATH="$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B prepare.py "$D/lcw_second_dynamics.iSPvq3sb/drug-turnover" data_reproduce
diff -qr data_v2 data_reproduce
"$P" -B fit.py data_reproduce/daughters.npz runs/reproduce
diff -qr runs/main runs/reproduce
"$P" -B replay.py data_reproduce/daughters.npz runs/reproduce > runs/reproduce_verification.json
cmp runs/verification.json runs/reproduce_verification.json
sha256sum -c --quiet runs/archive.sha256
~~~

[数据回执](source.json) · [逐重复评分](scores.json) · [独立复算](verification.json) · [服务器文件哈希](archive.sha256)
