# 在授权服务器复算

本轮工作目录为 /root/autodl-tmp/lcw_factorial_functional_state_20261211。完整逐四角预测、训练权重、物理孔读出与原始公开表均在服务器。以下命令在该目录运行，且不更新旧实验。

~~~sh
D=/root/autodl-tmp
ECO="$D/lcw_temporal_lineage.TiIUlxdk/drug/ecology"
SRC="$D/lcw_drug_memory_external.vcpq4Ifp"
HERE="$PWD"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$D/lcw_state_feedback_20261211:$ECO:$ECO/deps:$SRC:$D/lcw_functional_branch30_20261203/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B factorial_counts.py --data "$ECO" --out runs/factorial_archive
"$PY" -B well_repeatability.py --author "$ECO/authors/Validation/_Excel" --prior "$ECO/predictions.npz" \
  --scores runs/factorial_archive/summary.json --out runs/wells
cd "$SRC"
"$PY" -B "$HERE/a204_factorial.py" --out "$HERE/runs/a204_checked"
cd "$HERE"
"$PY" -B verify_results.py --runs runs --out verification.json
~~~

分亚群标签、胞种、共用时序及排除项沿用原工作簿和重复核验。所有完整实验产物见[主实验校验](factorial_result.sha256)、[互斥孔校验](wells_result.sha256)和[A204 校验](a204_result.sha256)。
