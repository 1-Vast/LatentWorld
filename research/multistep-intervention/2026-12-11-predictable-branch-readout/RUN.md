# 授权服务器复跑

工作目录为 /root/autodl-tmp/lcw_predictable_branch_readout_20261211。复用 Popov 和 Lindholm 锁定面板。融合读出、核系数、真实时距率和逐供体完整预测保留在 runs/primary，独立复跑为 runs/replay。本地存放代码、方案和可复算汇总。

~~~bash
D=/root/autodl-tmp
cd "$D/lcw_predictable_branch_readout_20261211"
C="$D/lcw_chronic_to_acute_bridge_20261211"
R="$D/lcw_factorial_rna_memory_20261211"
P=/root/miniconda3/bin/python
export PYTHONPATH="$C:$R:$D/lcw_state_reuse_20261202/pulses:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B query.py "$R/panels/acute.npz" "$R/panels/muscle.npz" runs/primary
"$P" -B verify.py runs/primary "$R/panels/acute.npz" "$R/panels/muscle.npz" >runs/verification.json
~~~

[已登记的原始数据与输入来源](../2026-12-11-factorial-rna-memory/RUN.md) · [归档指纹](archive.sha256)
