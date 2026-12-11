# 复算与数据范围

本包服务器路径为 `/root/autodl-tmp/lcw_predictive_partition_20261211`。上游 `/root/autodl-tmp/lcw_action_conditioned_distribution_flow_20261211/runs/natural` 保存训练确定的基因表达轴、区间阈值、共享 24 小时核、按原始独立培养划分的各日分布及细胞数。所有供体推理、权重及逐培养预测在服务器保存。三态预测继承既有自然分化核，没有新增训练数据；该面板缺少新的动作后缀。

~~~sh
cd /root/autodl-tmp/lcw_predictive_partition_20261211
D=/root/autodl-tmp
export PYTHONPATH="$D/lcw_action_conditioned_distribution_flow_20261211:$D/lcw_state_reuse_20261202/pulses:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/miniconda3/bin/python
"$PY" -B collision.py
"$PY" -B quotient.py
"$PY" -B lost_coordinate.py
"$PY" -B partition.py --natural-run "$D/lcw_action_conditioned_distribution_flow_20261211/runs/natural" --out runs/partition
~~~

数学碰撞考察给定核对纯微状态的预测差；实测泛化只使用真实留出培养的群体混合物。项目历史已多次查看这批测试结果；每次拟合仍隔离供体和培养，但重复分析不新增独立人群。
