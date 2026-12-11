# 复算与服务器归档

在已授权服务器运行。原始材料继续保存在既有研究区。下列命令用新的重跑目录，保留归档原件。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_pseudotime_shared_flow_20261211"
P=/root/miniconda3/bin/python
export PYTHONPATH="$D/lcw_end_to_end_pretraining_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/reproduce
"$P" -B experiment.py "$D/lcw_corpora_20261204/large/temporal/edges.npz" \
    "$D/lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz" runs/reproduce/natural
export PYTHONPATH="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages:$PYTHONPATH"
"$P" -B prepare_actions.py "$D/lcw_three_tests_20261202a" runs/reproduce/larry.npz
"$P" -B actions.py runs/reproduce/larry.npz runs/reproduce/actions
"$P" -B verify.py runs/reproduce/natural runs/reproduce/actions > runs/reproduce/verification.json
sha256sum -c runs/archive.sha256
~~~

参考归档为 runs/primary、runs/actions、runs/larry.npz。每个预算的 NPZ 包含自然流参数、预测中态、读出权重及完整 RNA 预测。动作 NPZ 按折保存转移参数、读出权重、两步状态和预测。两个自然图及五个动作图单独归档。独立重新拟合是在相同固定数据上检验可重复性。自然图的特征值使用 $10^{-12}$ 绝对容差，其他自然评分和动作评分逐项相等。验证程序另从保存的中态重放并重算汇总。

[报告](REPORT.md) · [协议](PROTOCOL.md) · [复拟合记录](repeat.json) · [校验清单](archive.sha256)
