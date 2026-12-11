#!/usr/bin/env bash
set -eu

result=${1:-runs/confirmed}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/root/autodl-tmp/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages
python_bin=/root/miniconda3/bin/python

"$python_bin" -B landscape.py source/figshare "$result"
"$python_bin" -B verify_landscape.py "$result" > "$result/verification.json"
