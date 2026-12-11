# 未见时距的远端复算

权重、完整预测、时序面板与计分日志均使用授权服务器。工作目录为 `/root/autodl-tmp/lcw_held_duration_20261211`。球体计数沿用已归档的定标和去重。原始光刺激时序来自前轮固定采集日面板；需要分开报告细胞、技术孔和独立采集日。

~~~sh
D=/root/autodl-tmp
cd "$D/lcw_held_duration_20261211"
ECO="$D/lcw_temporal_lineage.TiIUlxdk/drug/ecology"
PULSE_DATA="$D/lcw_pulse_state_response_20261211"
export PYTHONPATH="$D/lcw_state_feedback_20261211:$ECO:$ECO/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/miniconda3/bin/python
"$PY" -B variable_duration.py --ecology "$ECO" --out runs/functional_duration
"$PY" -B phase_audit.py --ecology "$ECO" --out runs/functional_duration/phase.json
"$PY" -B optical_clock_audit.py --panels "$PULSE_DATA" --out runs/optical_clock.json
"$PY" -B optical_duration.py --panels "$PULSE_DATA" --out runs/optical_final
"$PY" -B optical_scales.py --panels "$PULSE_DATA" --out runs/optical_scales
for r in optical_final optical_scales/fast2_slow10 optical_scales/fast5_slow25; do
  "$PY" -B optical_replay.py --panels "$PULSE_DATA" --source "runs/$r" --out "runs/$r/cells"
done
~~~
