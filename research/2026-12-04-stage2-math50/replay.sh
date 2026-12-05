#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$(dirname "$src")/lcw_stage2_math50_replay.XXXXXX")
for f in PROTOCOL.md FOLLOWUP.md DECISION.md design.py panels.py experiment.py functional.py count_models.py paired_risk.py decision.py audit.py verify.py; do cp "$src/$f" "$work/"; done
cd "$work"
export PATH=/root/miniconda3/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=../lcw_three_tests_20261202a/deps-official:../lcw_server_rollout_20261201/deps:../lcw_functional_branch30_20261203/deps:../lcw_midpoint_diagnosis100_20261203/deps
python experiment.py develop
lock=$(sha256sum lock.json | cut -d' ' -f1)
test "$lock" = "$(sha256sum "$src/lock.json" | cut -d' ' -f1)"
python experiment.py confirm "$lock"
python functional.py "$lock"
python count_models.py
python paired_risk.py
python decision.py
python audit.py
python verify.py "$src"
cp replay.json "$src/replay.json"

