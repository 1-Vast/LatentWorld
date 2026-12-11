# LW-STATE-003 复跑与验收

远程根目录为 `/root/autodl-tmp/lw_state_003`。从该目录执行以下命令，`replay` 使用新路径。

```bash
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
PRIOR=/root/autodl-tmp/lw_protocol_20261207
STATE=/root/autodl-tmp/lw_state_002
"$P" -B code/readout.py --prior "$PRIOR" --state "$STATE" --out replay
"$P" -B code/half_bag.py --prior "$PRIOR" --state "$STATE" --out replay/r3
"$P" -B code/source_pooling.py --prior "$PRIOR" --out replay/r4_final
```

R1/R2、R3 和 R4 各有逐边 CSV 与汇总 JSON。复算时先在同一轨迹内平均，再在培养内对轨迹等权，最后对培养等权。按种子合并的历史统计在 MSE 层平均，最后开平方。R3 先对每条边的 20 个划分和两个锚点方向平均，再跟其他实验使用同样的培养权重。R4 首次调用携带了脚本未使用的 `--state` 参数，修正后完成。随后补做两档有效自由度对照，交付结果位于 `evidence/r4_final`。 [协议](PROTOCOL.md) · [结果说明](REPORT.md) · [校验清单](evidence.sha256) · [参数错误日志](logs/source_pooling.log)
