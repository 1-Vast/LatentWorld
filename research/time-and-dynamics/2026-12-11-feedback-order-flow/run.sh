#!/usr/bin/env bash
set -eu
D=/root/autodl-tmp
R=${1:-runs/final}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_clocked_order_kernel_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
P=/root/miniconda3/bin/python
"$P" -B experiment.py "$D/lcw_clocked_order_kernel_20261211/runs" \
    "$D/lcw_pulse_state_response_20261211/irregular" "$R"
"$P" -B verify.py "$R" > "$R/verification.json"
