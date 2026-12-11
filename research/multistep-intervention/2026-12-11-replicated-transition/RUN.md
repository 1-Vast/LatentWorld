# 远端复算与输入登记

本包归档在授权服务器的 /root/autodl-tmp/lcw_replicated_transition_20261211。raw/hpc/ 保存原始 GEO 数据，panels/ 保存两份标准化实验，runs/ 保存模型权重、中间态、完整预测及误差表。下列命令在服务器运行。OUT 是独立复算目录，既有包作为只读输入。软件版本和数据哈希见[文件校验清单](remote_manifest.json)。

~~~bash
set -eu
D=/root/autodl-tmp
cd "$D/lcw_replicated_transition_20261211"
OLD="$D/lcw_factorial_rna_memory_20261211"
WM="$D/lcw_clonal_rna_branch_flow_20261211"
GH="$D/lcw_v5_report10_20261203/history"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$D/lcw_state_reuse_20261202/pulses:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d "$PWD/replay.XXXXXX")
sha256sum -c design_before_fits.sha256
~~~

**跨实验室 Dex 前史。** GSE119843 有 15 份急性样本，GSE119842 取另 11 份洗脱末样本。平台注释表、两个系列矩阵、作者样本表和芯片及培养编号均可追溯。可以直接用归档面板复跑预测。[样本说明](SOURCES.md) · [外部读出](HPC.md)

~~~bash
"$PY" -B prepare_hpc.py --raw raw/hpc --out panels/hpc.npz
HP=(--source "$OLD/panels/a549.npz" --target panels/hpc.npz)
"$PY" -B priming_transfer.py "${HP[@]}" --out "$OUT/priming"
"$PY" -B priming_transfer.py "${HP[@]}" --out "$OUT/priming" --verify-only
"$PY" -B verify_priming.py "${HP[@]}" --run "$OUT/priming"
"$PY" -B response_ratio.py "${HP[@]}" --out "$OUT/ratio"
"$PY" -B response_ratio.py "${HP[@]}" --out "$OUT/ratio" --verify-only
"$PY" -B wash_update.py "${HP[@]}" --wash panels/hpc_washout.npz --out "$OUT/wash"
~~~

**持续给药与真实换药。** 读取原始克隆计数、既有整路线划分和实际单细胞读出。先前使用嵌套验证的直接模型位于旧包 direct/，一并按当前受测行评分。clone_transfer.py 在运行结束时独立重算拟合、身份和主要损失。CDF 复核重新读取整数稀疏计数和细胞身份。[RNA 及 CDF 主结果](REPORT.md) · [旧包与原始文件](../2026-12-11-clonal-rna-branch-flow/RUN.md)

~~~bash
"$PY" -B clone_transfer.py --strict "$WM/strict" --counts "$GH/wm989_counts.npz" --groups "$GH/wm989_groups.tsv" --out "$OUT/clone"
"$PY" -B clone_distribution.py --cells "$WM/CELLS" --run "$OUT/clone" --legacy "$WM" --out "$OUT/clone_distribution"
"$PY" -B verify_clone_distribution.py --cells "$WM/CELLS" --run "$OUT/clone" --distribution "$OUT/clone_distribution"
~~~

**开环、切点更新与联合训练。** 真实时序取 Popov 7 人的肌肉样本。静态预训练只用独立 Lindholm 9 人的分布，两个研究依据基因标识对齐。每折保留训练行、留出单位和观测预算。future_gain.py 的完整模型由逐折状态、校准系数及对应的急性恢复场共同定义。[肌肉面板生成方法](../2026-12-11-factorial-rna-memory/RUN.md)

~~~bash
A="$OLD/panels/acute.npz"
S="$OLD/panels/muscle.npz"
"$PY" -B acute_crossfit.py --panel "$A" --out "$OUT/acute"
"$PY" -B acute_crossfit.py --panel "$A" --out "$OUT/acute" --verify-only
"$PY" -B future_gain.py --panel "$A" --parent "$OUT/acute" --out "$OUT/gain"
"$PY" -B future_gain.py --panel "$A" --parent "$OUT/acute" --out "$OUT/gain" --verify-only
"$PY" -B acute_joint.py --static "$S" --panel "$A" --out "$OUT/joint"
"$PY" -B acute_joint.py --static "$S" --panel "$A" --out "$OUT/joint" --verify-only
~~~

本地保存文档、程序、样本登记及小型汇总。WM989 的真实单细胞读出、HPC 的逐基因预测和人体时序模型的全部预测均在远端。状态参数及真值分别归档在 runs/clone/、runs/clone_distribution/、runs/priming/、runs/ratio/、runs/wash/、runs/acute/、runs/gain/ 和 runs/joint/。[证据边界与结论](REPORT.md)
