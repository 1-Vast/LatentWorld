# 授权服务器复算

使用已登记的 Ram 等 MCF10A EKAR 面板。主拟合在 runs/primary，独立重拟合在 runs/refit，两者的 scores.json 内容逐字节一致。下列命令写入新的复算目录。完整训练参考图、每个动作的读出系数、测试细胞级双臂预测及实际读出均保存在服务器。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_within_stage_ekar_20261211"
P=/root/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_pseudotime_shared_flow_20261211:$D/lcw_end_to_end_pretraining_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
"$P" -B progress.py "$D/lcw_branch_predictive_flow_20261211/ekar_source/panel" runs/reproduce
cmp runs/primary/scores.json runs/reproduce/scores.json
"$P" -B replay.py "$D/lcw_branch_predictive_flow_20261211/ekar_source/panel" runs/reproduce
sha256sum -c runs/archive.sha256
~~~

[方案](PROTOCOL.md) · [逐日和逐孔证据](scores.json) · [独立复算](verification.json) · [归档哈希](archive.sha256)
