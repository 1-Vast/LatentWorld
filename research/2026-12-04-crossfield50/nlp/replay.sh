#!/usr/bin/env bash
set -eu
code=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d /root/autodl-tmp/lcw_crossfield50_nlp_replay.XXXXXXXX)
study=/root/autodl-tmp/lcw_midpoint_diagnosis100_20261203
base=/root/autodl-tmp
export PYTHONPATH="$study:$study/deps:$base/lcw_functional_branch30_20261203/deps:$base/lcw_functional_branch30_20261203:$base/lcw_cvbranch30_20261203:$base/lcw_etg20_20261203/tensor:$base/lcw_etg20_20261203/scaling/v4:$base/lcw_three_tests_20261202a/deps-official:$base/lcw_server_rollout_20261201/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_MAIN_FREE=1
py=/root/miniconda3/bin/python
cd "$out"
"$py" -B "$code/run.py" primary
"$py" -B "$code/run.py" replay
"$py" -B "$code/verify.py"
"$py" -B "$code/dependence.py" shape
"$py" -B "$code/rotations.py"
"$py" -B "$code/interchange.py"
printf '%s\n' "$out"
