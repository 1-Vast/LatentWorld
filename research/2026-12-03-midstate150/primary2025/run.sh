#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PARENT=/root/autodl-tmp/lcw_midstate150_20261203
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export PYTHONPATH="$PWD/extra" LCW_CORE="$PARENT/working" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
weights=${1:?run or selected}
if [[ ! -f expression.npz ]]; then
    echo '50c176f5986283a54a9dddab232b291328b6a906b2f2651534618692e03714a1  full0.pq' | sha256sum -c -
    "$PY" slice.py
fi
test -r "$PARENT/$weights/natural.json"
"$PY" fit_panel.py --weights "$weights" --out "eval-$weights"
"$PY" verify.py "eval-$weights" "$weights"
