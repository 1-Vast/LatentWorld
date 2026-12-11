#!/usr/bin/env bash
set -eu
D=/root/autodl-tmp
EKAR="$D/lcw_branch_predictive_flow_20261211"
P=/root/miniconda3/bin/python
R=${1:-runs/final}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B innovation.py "$EKAR/ekar_source/panel" "$EKAR/ekar" "$R"
"$P" -B verify.py "$R" > "$R/verification.json"
