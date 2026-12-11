# LW-STATE-006 复跑

在 AutoDL `/root/autodl-tmp/lw_state_006/20261207` 下使用以下命令，选择未占用的输出路径。

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
PRIOR=/root/autodl-tmp/lw_protocol_20261207
STATE=/root/autodl-tmp/lw_state_002
"$P" -B timed_run.py logs/replay_resources.json natural_proxy.py --prior "$PRIOR" --state "$STATE" --budget BUDGET.json --out evidence/replay
"$P" -B timed_run.py logs/operator_replay_resources.json operator_controls.py --out evidence/operators_replay.json
```

本地 `python -B independent_score.py` 从发布的 `evidence/natural_final/per_edge.csv` 复算汇总。`BUDGET.json` 记录三种子和训练配置。远端输出目录 `evidence/natural` 为首轮，`evidence/natural_final` 为追加算子比较后的发布轮。
