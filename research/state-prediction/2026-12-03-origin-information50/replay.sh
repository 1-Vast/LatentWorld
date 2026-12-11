#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)
dest=$(mktemp -d "$(dirname "$src")/lcw_origin50_replay.XXXXXX")
cd "$dest"
for f in PROTOCOL.md SENSITIVITY.md celltag_sources.json prepare.py belief.py develop.py confirm.py audit.py sensitivity.py views.py replay_verify.py; do cp "$src/$f" .; done
ln -s "$src/raw" raw
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="../lcw_three_tests_20261202a/deps-official:../lcw_server_rollout_20261201/deps:../lcw_functional_branch30_20261203/deps:../lcw_midpoint_diagnosis100_20261203/deps"
py=/root/miniconda3/bin/python
"$py" prepare.py
"$py" develop.py
lock=$(sha256sum lock.json | cut -d' ' -f1)
"$py" confirm.py "$lock"
"$py" sensitivity.py
"$py" views.py
"$py" audit.py
"$py" replay_verify.py "$src"
cp replay.json "$src/replay.json"

