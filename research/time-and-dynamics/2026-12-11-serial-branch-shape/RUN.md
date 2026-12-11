# 授权服务器复跑

工作目录 /root/autodl-tmp/lcw_serial_branch_shape_20261211。原始板表和已有训练结果读自同一服务器旧归档。新工作簿只写入新目录，完整预测保存在 results 下。

~~~sh
D=/root/autodl-tmp
S="$D/lcw_serial_dose_state_20261211"
TREE="$D/lcw_culture30_20261203.n3DUWt/howard-tree.json"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$S:$D/lcw_functional_branch30_20261203/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B shape.py "$S" results/primary
"$PY" -B verify.py "$S" results/primary > verification.json
"$PY" -B correction.py "$S" results/primary/scores.json "$TREE" results/correction
"$PY" -B shallow.py "$S" > shallow_support.json
"$PY" -B refit.py "$S" results/primary/scores.json results/correction/corrected.json results/refit
~~~
