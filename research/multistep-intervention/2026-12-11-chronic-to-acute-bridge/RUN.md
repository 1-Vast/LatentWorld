# 授权服务器复跑

工作目录为 /root/autodl-tmp/lcw_chronic_to_acute_bridge_20261211。原始 Popov 及 Lindholm RNA 面板、逐折权重、两种切点预算的输入和完整预测都位于授权工作区。模型只读既有数据。基因按照确认的 Ensembl 标识对齐。局部代码和紧凑评分按研究格式归档。

~~~bash
D=/root/autodl-tmp
cd "$D/lcw_chronic_to_acute_bridge_20261211"
R="$D/lcw_factorial_rna_memory_20261211"
P=/root/miniconda3/bin/python
export PYTHONPATH="$R:$D/lcw_state_reuse_20261202/pulses:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B bridge.py "$R/panels/acute.npz" "$R/panels/muscle.npz" runs/final
"$P" -B verify.py runs/final >runs/verification.json
"$P" -B challenge.py "$R/panels/acute.npz" "$R/panels/muscle.npz" runs/final >runs/challenge.json
~~~

[公开原始样本的整理及指纹](../2026-12-11-factorial-rna-memory/RUN.md)
