# 远端复算

数据、拟合权重和完整预测保存在授权服务器 `/root/autodl-tmp/lcw_rollout_supervision_20261211`。静态阶段从已有 Tabula h5ad 的原始 CSR 读取登记细胞，累计供体等权均值和协方差。数据无需重新下载。时序复用 `lcw_corpora_20261204/large/temporal/edges.npz` 的实际群体观测，代码和数值摘要在本地研究目录。

~~~sh
D=/root/autodl-tmp
cd "$D/lcw_rollout_supervision_20261211"
NAT="$D/lcw_action_conditioned_distribution_flow_20261211/runs/natural"
PART="$D/lcw_predictive_partition_20261211"
export PYTHONPATH="$PART:$D/lcw_action_conditioned_distribution_flow_20261211:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/miniconda3/bin/python
"$PY" -B static_atlas.py
"$PY" -B atlas_forecast.py
"$PY" -B atlas_decay.py
"$PY" -B rollout.py --natural-run "$NAT" --partition-run "$PART/runs/partition" --out runs/rollout_final
~~~

静态轴的训练有时序来源的基因筛选，此处比较在该固定面板上静态协方差的作用。数据和划分沿用既有研究。完整收据及差异见本目录的协议、结果和摘要。
