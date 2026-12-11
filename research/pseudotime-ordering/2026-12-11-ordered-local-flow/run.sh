#!/usr/bin/env bash
set -eu
R=${1:-runs/primary}
if [ "$#" -gt 0 ]; then shift; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=/root/autodl-tmp
export PYTHONPATH="$D/lcw_pseudotime_shared_flow_20261211:$D/lcw_end_to_end_pretraining_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
P=/root/miniconda3/bin/python
mkdir -p "$R"
"$P" -B fit_order.py "$D/lcw_corpora_20261204/large/temporal/edges.npz" \
  "$D/lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz" \
  "$D/lcw_pseudotime_shared_flow_20261211/runs/primary" "$R" "$@"
"$P" -B evaluate_order.py "$R" > "$R/verification.json"
