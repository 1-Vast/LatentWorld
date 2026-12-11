# 授权服务器复算

服务器工作目录为 `/root/autodl-tmp/lcw_state_feedback_20261211`。计数实验复用作者定标计数和面积归档及已经去重的处理菜单。此处三次拟合分别为主要模型、同参数的段首读取消融，以及固定年龄时的组成残差检验。权重和完整预测留在该目录。

~~~sh
D=/root/autodl-tmp
cd "$D/lcw_state_feedback_20261211"
ECO="$D/lcw_temporal_lineage.TiIUlxdk/drug/ecology"
WM="$D/lcw_action_conditioned_distribution_flow_20261211/runs/wm_field"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$ECO:$ECO/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B functional_feedback.py --ecology "$ECO" --out runs/functional_snapshot
"$PY" -B functional_tradeoff.py runs/functional_snapshot
"$PY" -B functional_residual.py --ecology "$ECO" --out runs/functional_residual
"$PY" -B wm_feedback.py --wm-run "$WM" --rollout-code "$D/lcw_drug_rollout_supervision_20261211/wm_rollout.py" --out runs/wm_feedback
~~~

本地只有协议、代码、汇总结果及远端核验清单。模型训练从合法参考数据中只读取两种初始比例的持续处理。全部换药日程与目标比例的处理结果只用于评价。
