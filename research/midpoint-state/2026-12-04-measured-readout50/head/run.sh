#!/bin/bash
set -eu
cd "$(dirname "$0")"
BASE=/root/autodl-tmp
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$BASE/lcw_three_tests_20261202a/deps-official:$BASE/lcw_server_rollout_20261201/deps:$BASE/lcw_functional_branch30_20261203/deps:$BASE/lcw_midpoint_diagnosis100_20261203/deps:$BASE/lcw_menu50_20261203.uE2PHH/deps"
sha256sum -c protocol.sha256
/root/miniconda3/bin/python -u experiment.py develop
/root/miniconda3/bin/python -u experiment.py confirm
