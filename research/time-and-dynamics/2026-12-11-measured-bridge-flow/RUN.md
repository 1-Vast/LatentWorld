# 授权服务器复跑

服务器路径 /root/autodl-tmp/lcw_measured_bridge_flow_20261211。原始面板、权重、逐窗预测和中态重放文件留在授权远程。代码和宏平均、日期分数留在研究归档。

~~~sh
D=/root/autodl-tmp
SOURCE="$D/lcw_pulse_state_response_20261211"
LEGACY="$D/lcw_state_reuse_20261202/pulses"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$SOURCE:$D/lcw_functional_branch30_20261203/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B bridge.py "$SOURCE" "$LEGACY" runs/primary
"$PY" -B verify.py "$SOURCE" "$LEGACY" runs/primary > verification.json
"$PY" -B calibrate.py "$SOURCE" "$LEGACY" runs/primary runs/calibrated
"$PY" -B verify.py "$SOURCE" "$LEGACY" runs/calibrated runs/primary > calibration_verification.json
~~~
