# 冻结预测的复算

在授权服务器中，从放有本包代码和校验清单的目录运行。已有模型模块位于上一轮服务器目录。命令只读取归档，用冻结参数重放，写出新的汇总文件。

~~~sh
base=/root/autodl-tmp
state="$base/lcw_state_feedback_20261211"
ecology="$base/lcw_temporal_lineage.TiIUlxdk/drug/ecology"
export PYTHONPATH="$state:$ecology:$ecology/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c closure_source.sha256
/root/miniconda3/bin/python -B closure.py --runs "$state/runs" --out closure_scores.json
sha256sum -c closure_result.sha256
~~~

本地合成用例只需要 Python、NumPy 和 SciPy。可在本包目录运行。

~~~sh
python -B -m unittest -v test_closure
~~~
