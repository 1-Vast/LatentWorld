# LW-STATE-005 复跑

从 AutoDL `/root/autodl-tmp/lw_state_005/20261207-cpu` 启动。保持已有依赖版本，选择新的输出目录。

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
PRIOR=/root/autodl-tmp/lw_protocol_20261207
STATE=/root/autodl-tmp/lw_state_002
"$P" -B timed_run.py logs/replay_e00.json /root/autodl-tmp/lw_state_004/independent_reader.py --prior "$PRIOR" --state "$STATE" --out evidence/replay_e00
"$P" -B timed_run.py logs/replay_e01.json noise.py --prior "$PRIOR" --state "$STATE" --out evidence/replay_e01
"$P" -B timed_run.py logs/replay_e02_e04.json diagnostics.py --prior "$PRIOR" --state "$STATE" --out evidence/replay_e02_e04
```

本地验收运行 `python -B independent_score.py`。解析等价复跑入口为 `python -B analytic_controls.py --out evidence/analytic_controls.json`。
