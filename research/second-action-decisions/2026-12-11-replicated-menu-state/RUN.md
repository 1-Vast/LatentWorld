# 远程复算

在已授权服务器执行。原工作簿、完整状态和拟合参数都留在既有服务器。独立重拟合写入新目录。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_replicated_menu_state_20261211"
E="$D/lcw_temporal_lineage.TiIUlxdk/drug/ecology"
P=/root/miniconda3/bin/python
export PYTHONPATH="$E:$E/deps:$D/lcw_state_feedback_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$P" -B support.py "$E" > runs/support_reproduce.json
cmp runs/support.json runs/support_reproduce.json
"$P" -B policy.py "$E" runs/reproduce
"$P" -B replay.py "$E" runs/reproduce
cmp runs/primary/summary.json runs/reproduce/summary.json
cmp runs/primary/complete.json runs/reproduce/complete.json
sha256sum -c runs/archive.sha256
~~~

[报告](REPORT.md) · [存档哈希](archive.sha256)
