# 授权服务器复跑

工作目录为 /root/autodl-tmp/lcw_culture_specific_gain_20261211。复用历史浅层训练与深层仪器计数，GH1950 的作者文件和原始计数已校验，其他两板使用原始仪器孔排序配对处理后计数。完整推理结果、参数与缓存状态保存在 runs。

~~~bash
D=/root/autodl-tmp
cd "$D/lcw_culture_specific_gain_20261211"
S="$D/lcw_serial_dose_state_20261211"
B="$D/lcw_serial_branch_shape_20261211"
M="$D/lcw_serial_memory_value_20261211"
P=/root/miniconda3/bin/python
export PYTHONPATH="$M:$S:$B:$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B gain.py "$S" "$B" "$M/inputs" runs/admitted
"$P" -B verify.py runs/admitted >runs/verification.json
~~~

[前轮数据匹配和源文件](../2026-12-11-serial-memory-value/RUN.md)
