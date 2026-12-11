# 远程复算

在已授权服务器运行。原作者工作簿和培养身份审计沿用已登记来源，完整状态、权重和预测只存远程。下列命令使用新的目录来复算。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_within_stage_fish_20261211"
F="$D/lcw_ap1_branch_memory_20261211"
P=/root/miniconda3/bin/python
export PYTHONPATH="$F:$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/lcw_pseudotime_shared_flow_20261211:$D/lcw_end_to_end_pretraining_20261211"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B progress.py "$F/sources/main_source.xlsx" "$F/fish_workbook_audit.json" runs/reproduce
"$P" -B replay.py runs/primary runs/reproduce
"$P" -B bounded_readout.py runs/reproduce/predictions.json > runs/bounded_reproduce.json
cmp runs/bounded.json runs/bounded_reproduce.json
sha256sum -c runs/archive.sha256
~~~

归档主拟合为 runs/primary，独立重拟合为 runs/replay。每折保存切点读出、半程读出、固定生成元的目标位置、各候选斜率与完整预测，并登记互斥细胞预算和留二交换设定。

[报告](REPORT.md) · [归档哈希](archive.sha256)
