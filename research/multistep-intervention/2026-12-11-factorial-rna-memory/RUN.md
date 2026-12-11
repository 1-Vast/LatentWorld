# 服务器复算

本轮远端目录为 `/root/autodl-tmp/lcw_factorial_rna_memory_20261211`。原始输入在 raw/ 和 sources/，标准化表达、样本登记在 panels/，逐折权重、切点、预测及误差账本在 runs/。本地保留程序、协议、汇总和文件哈希。所用环境为 Python 3.10.8、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3。各算子均有小样本闭式或线性代数解，服务器 CPU 单线程即可复算。

在该目录打开服务器 shell，先加载环境。重算时将输出定向到新的 replay 子目录，保留原始证据。外网数据更新时以原始来源、MD5 和归档 SHA-256 为准。

~~~bash
set -eu
cd /root/autodl-tmp/lcw_factorial_rna_memory_20261211
D=/root/autodl-tmp
export PYTHONPATH="$D/lcw_state_reuse_20261202/pulses:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/miniconda3/bin/python
OUT=$(mktemp -d "$PWD/replay.XXXXXX")
sha256sum -c design_before_fits.sha256
~~~

现有 panels/ 可直接使用。需从公开原始文件复建面板时，在上一步的 shell 中执行下列命令；首次使用 RAW 数据时需要访问官网。小鼠运行登记由归档的 sources/ 和 ncbi_other_sources.tsv 提供。[数据来源、标签冲突及可核验单位](SOURCES.md)

~~~bash
"$PY" -B study_runs.py
"$PY" -B load_a549.py --raw raw/a549 --out panels/a549.npz
"$PY" -B load_mouse.py --catalog ncbi_other_sources.tsv --sources sources --raw raw --out panels
"$PY" -B prepare_muscle.py --raw sources/muscle --out panels
"$PY" -B prepare_acute.py --raw raw/acute --out panels/acute.npz
~~~

人体急性运动及严格分支留出复算如下。第一项含 7 个单人留出和 21 个双人留出，并在每个训练折内重新选择基因和标记。第二项的独立读取审计重建 280 组预测和 1,120 条误差，另用读取白名单检查四种遮蔽。

~~~bash
"$PY" -B acute_flow.py --panel panels/acute.npz --out "$OUT/acute"
"$PY" -B acute_flow.py --panel panels/acute.npz --out "$OUT/acute" --verify-only
"$PY" -B acute_oracle.py --panel panels/acute.npz --out "$OUT/acute"
"$PY" -B unseen_branch.py --panel panels/acute.npz --out "$OUT/unseen_branch"
"$PY" -B verify_unseen.py --panel panels/acute.npz --out "$OUT/unseen_branch"
"$PY" -B unseen_branch.py --panel panels/acute.npz --out "$OUT/platform_branch" --platform-out
~~~

A549 用相同 12 个文库评估群体均值与培养间读出分布。四格有编号但物理单位未跨格配对的 A549、肝脏均另作独立臂的精确留出。下列代码也覆盖 C10 两套标签和 Lindholm 的配对验证。

~~~bash
for s in a549 liver c10 c10_filename muscle; do
  "$PY" -B factorial_flow.py --panel "panels/$s.npz" --out "$OUT/$s"
  "$PY" -B verify_factorial.py --panel "panels/$s.npz" --run "$OUT/$s"
done
for s in a549 liver; do
  "$PY" -B unpaired.py --panel "panels/$s.npz" --out "$OUT/unpaired_$s"
  "$PY" -B selective_flow.py --panel "panels/$s.npz" --out "$OUT/selective_$s"
  "$PY" -B verify_selective.py --panel "panels/$s.npz" --run "$OUT/selective_$s" --out "$OUT/selective_$s/verification.json"
done
"$PY" -B a549_law.py --panel panels/a549.npz --out "$OUT/a549_law"
"$PY" -B selective_flow.py --paired --panel panels/muscle.npz --out "$OUT/selective_muscle"
"$PY" -B verify_selective.py --panel panels/muscle.npz --run "$OUT/selective_muscle" --out "$OUT/selective_muscle/verification.json"
for s in c10_trajectory c10_filename_trajectory muscle_trajectory; do
  study=c10
  if test "$s" = muscle_trajectory; then study=muscle; fi
  "$PY" -B trajectory.py --study "$study" --panel "panels/$s.npz" --out "$OUT/$s"
  "$PY" -B trajectory.py --study "$study" --panel "panels/$s.npz" --out "$OUT/$s" --verify-only
done
"$PY" -B muscle_control.py --initial panels/muscle_initial.npz --trajectory panels/muscle_trajectory.npz --out "$OUT/muscle_control"
~~~

恢复场的权重和同一次前缀生成的状态在 runs/acute/held*_fold*.npz，包含用于数值重放的 z0、阶段中态、共同恢复生成元及训练基因顺序。严格留分支的可见训练行、15 个标记、两个割线、完整外推预测及实测变化在 runs/unseen_branch/held*_arm*.npz。A549 的全量两点预测分布、来源培养和实测读数在 runs/a549_law/laws/。小型摘要的文件名与内部字段见[主报告](REPORT.md)。[远端文件逐项 SHA-256](remote_manifest.json)
