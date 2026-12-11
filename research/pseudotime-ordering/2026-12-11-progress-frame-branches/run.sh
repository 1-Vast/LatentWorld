#!/usr/bin/env bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
R=${1:-runs/final}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/lcw_choice_conditioned_state_20261211"
"$P" -B experiment.py "$D/lcw_pseudotime_shared_flow_20261211/runs/larry.npz" \
    "$D/lcw_branch_predictive_flow_20261211/populations.npz" "$R"
"$P" -B verify.py "$R" > "$R/verification.json"
