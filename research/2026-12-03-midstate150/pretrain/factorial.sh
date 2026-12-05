#!/usr/bin/env bash
set -eu
root=/root/autodl-tmp/lcw_midstate150_20261203
bench=/root/autodl-tmp/lcw_paperbench150_20261203.6sLEtB
py=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
cd "$root"
while [ ! -f budget.rc ]; do sleep 20; done
test "$(cat budget.rc)" = "0"
export PYTHONPATH="$root"
export LCW_CORE="$root/working"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -u factorial/factorial.py --first run --out factorial/run \
    --data /root/autodl-tmp/lcw_multistream_20261203/fusion \
    --benchmark "$bench" --kaggle-data "$bench" --kaggle-verified "$bench/verified-symbols.npz"
