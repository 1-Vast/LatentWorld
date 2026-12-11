# 远端复算与归档

授权服务器工作目录为 `/root/autodl-tmp/lcw_end_to_end_pretraining_20261211`。源数据是 `lcw_corpora_20261204/large/temporal/edges.npz` 的真实 RNA 群体相邻观测及 `lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz` 的静态协方差。全部输入矩阵、推理缓存、逐群体预测及训练权重留在服务器。本地仅保留代码、协议、统计与指纹。

~~~sh
D=/root/autodl-tmp
cd "$D/lcw_end_to_end_pretraining_20261211"
export PYTHONPATH="$D/lcw_rollout_supervision_20261211:$D/lcw_action_conditioned_distribution_flow_20261211:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/miniconda3/bin/python
"$PY" -B aliquot.py
"$PY" -B aliquot_repeatability.py
"$PY" -B joint_encoder.py --edges "$D/lcw_corpora_20261204/large/temporal/edges.npz" \
  --geometry "$D/lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz" --out runs/joint
"$PY" -B anchored_encoder.py --edges "$D/lcw_corpora_20261204/large/temporal/edges.npz" \
  --geometry "$D/lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz" --prior runs/joint --out runs/anchored
"$PY" -B gradient_paths.py --edges "$D/lcw_corpora_20261204/large/temporal/edges.npz" \
  --geometry "$D/lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz" --prior runs/joint --out runs/gradient_paths
~~~

互斥拆半用物理群体键得到，按同培养、同采样时点最少可用数配平，用相同的两份细胞在相邻边重放。端到端拟合与拆半实验的输入预算不同；它们的误差只与各自同预算基线比较。
