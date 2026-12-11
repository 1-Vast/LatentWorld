# 授权服务器复算

实验目录为 `/root/autodl-tmp/lcw_drug_rollout_supervision_20261211`。上游档案含先前制备的 WM239A 原始计数、文库记录及 WM989 整路线／克隆留出归档。完整预测、权重、逐折数组及生物学单位评分在服务器。本地只保存研究协议、脚本和汇总证据。

~~~sh
D=/root/autodl-tmp
cd "$D/lcw_drug_rollout_supervision_20261211"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/miniconda3/bin/python
"$PY" -B weekly_rollout.py --input "$D/lcw_external_rna_memory_20261211/source/weekly.npz" --out runs/weekly
"$PY" -B weekly_attribution.py
"$PY" -B weekly_increment.py
"$PY" -B weekly_same_action.py
"$PY" -B wm_rollout.py --wm-run "$D/lcw_action_conditioned_distribution_flow_20261211/runs/wm_field" --out runs/wm_rollout
"$PY" -B wm_origin.py --wm-run "$D/lcw_action_conditioned_distribution_flow_20261211/runs/wm_field" --out runs/wm_origin
~~~
