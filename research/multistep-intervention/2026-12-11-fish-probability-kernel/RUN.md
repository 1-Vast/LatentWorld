# 授权服务器复跑

工作目录为 /root/autodl-tmp/lcw_fish_probability_kernel_20261211。使用同一份原始工作簿，SHA-256 为 3ac13680705806ec6efba1cf72553af78e1957f5f7338b19beba2bb2b13153ba。逐培养权重、预测和中态按折保留在 runs/anchored 和独立复跑目录。本地只保存汇总、复算、协议和脚本。

~~~bash
D=/root/autodl-tmp
cd "$D/lcw_fish_probability_kernel_20261211"
F="$D/lcw_ap1_branch_memory_20261211"
P=/root/miniconda3/bin/python
export PYTHONPATH="$F:$D/lcw_functional_branch30_20261203/deps:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B kernel.py "$F/sources/main_source.xlsx" "$F/fish_workbook_audit.json" runs/anchored
"$P" -B verify.py runs/anchored >runs/verification.json
"$P" -B legacy.py "$F/sources/main_source.xlsx" runs/anchored >runs/legacy.json
~~~

[原培养样本和原始文件追踪](../2026-12-11-ap1-branch-memory/FISH_JOINT_RESULTS.md) · [归档指纹](archive.sha256)
