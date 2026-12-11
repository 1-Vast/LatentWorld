#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)
dest=$(mktemp -d "$(dirname "$src")/lcw_amp50_replay.XXXXXX")
for f in PROTOCOL.md DIRECTIONS.md SENSITIVITY.md data.py head.py policy.py develop.py evaluate.py secondary.py audit.py verify.py sources.json; do cp "$src/$f" "$dest/"; done
cd "$dest"
ln -s "$src/raw" raw
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=../lcw_three_tests_20261202a/deps-official:../lcw_server_rollout_20261201/deps:../lcw_functional_branch30_20261203/deps:../lcw_midpoint_diagnosis100_20261203/deps:../lcw_menu50_20261203.uE2PHH/deps
python develop.py
lock=$(sha256sum lock.json | cut -d' ' -f1)
test "$lock" = "$(sha256sum "$src/lock.json" | cut -d' ' -f1)"
python evaluate.py "$lock"
python secondary.py "$lock"
python audit.py
python verify.py "$src"
cp replay.json "$src/replay.json"

