# LW-STATE-002 复跑

从 `/root/autodl-tmp/lw_state_002` 执行以下命令。两个脚本读取 LW-MCLT-001 的冻结预测、代码和数据清单。使用新输出目录可与已提交的回执逐文件比较。

```bash
export CUDA_VISIBLE_DEVICES=
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
PRIOR=/root/autodl-tmp/lw_protocol_20261207
"$P" -B code/state_audit.py --prior "$PRIOR" --out evidence-replay
"$P" -B code/matched_rollout.py --prior "$PRIOR" --out evidence-replay/n6
```

本地记录含同一份逐边证据和 SHA-256 清单。执行环境和前序数据身份见 [前序环境回执](../2026-12-07-Shared-Hidden-State-Dynamics/v1/evidence/environment.json) 和 [冻结划分](../2026-12-07-Shared-Hidden-State-Dynamics/v1/evidence/split_manifest.json)。[误差、校准与采样脚本](code/remote/state_audit.py) · [匹配岭回归脚本](code/remote/matched_rollout.py)
