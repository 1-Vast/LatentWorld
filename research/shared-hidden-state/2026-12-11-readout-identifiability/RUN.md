# 授权服务器复跑

运行目录 /root/autodl-tmp/lcw_readout_identifiability_20261211。源训练参数从以往归档读取，代码和汇总可在项目内检查。全部新读出参数与逐对象输出保留在服务器的 runs/primary、runs/branch、runs/replay、runs/branch_replay。

~~~sh
D=/root/autodl-tmp
PY=/root/miniconda3/bin/python
R="$D/lcw_diffusionot_attribution_20261211"
B="$D/lcw_clocked_snapshot_branch_20261211"
P="$D/lcw_branch_predictive_flow_20261211/ekar_source/panel"
export PYTHONPATH="$R:$B:$D/lcw_functional_branch30_20261203/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B probe.py "$D/lcw_etg20_20261203/scaling/edges.npz" \
  "$D/lcw_joint_20261202/research/2026-12-01-predictive-state/panel.npz" \
  "$R/jerber_scores.json" "$R/snapshot_ot_factorial_result" runs/primary
"$PY" -B branch.py "$P" "$B/runs/primary" runs/branch
"$PY" -B verify.py runs/primary runs/branch "$P"
~~~
