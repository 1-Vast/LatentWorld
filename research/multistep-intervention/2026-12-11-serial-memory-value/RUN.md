# 授权服务器复跑

工作目录为 /root/autodl-tmp/lcw_serial_memory_value_20261211。拟合参数、全量状态和逐孔预测在 runs。GH1950 条件和作者工作簿存放于 inputs，原仪器表沿用已校验的来源。两个独立拟合目录的汇总逐字节一致。

~~~bash
D=/root/autodl-tmp
cd "$D/lcw_serial_memory_value_20261211"
S="$D/lcw_serial_dose_state_20261211"
B="$D/lcw_serial_branch_shape_20261211"
P=/root/miniconda3/bin/python
export PYTHONPATH="$S:$B:$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B memory.py "$S" "$B" runs/primary
"$P" -B transport.py "$S" "$B" inputs runs/primary runs/transport
"$P" -B verify.py . >runs/verification.json
~~~

[浅深板图像与元数据](../2026-12-11-serial-dose-state/RUN.md) · [原两张板的处理计数匹配](../../time-and-dynamics/2026-12-11-serial-branch-shape/RUN.md) · [GH1950 固定来源](gh1950_sources.json)
