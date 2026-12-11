#!/usr/bin/env bash
set -euo pipefail
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
S=/root/autodl-tmp/lcw_corpora_20261204/large/temporal/edges.npz
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export PYTHONPATH="$PWD/upstream"
M=evidence/split_manifest.json
R=evidence/representation
test -s "$R/training_receipt.json"
"$P" -B code/representation.py encode --manifest "$M" --out "$R"
"$P" -B code/probe.py --manifest "$M" --embeddings "$R/embeddings-development.npz" --out evidence/development-final
"$P" -B code/verify_scores.py evidence/development-final "$M"
"$P" -B code/freeze.py evidence
test "$("$P" -c 'import json; print(json.load(open("evidence/frozen_config.json"))["h1"])')" = FAIL

"$P" -B code/representation.py encode --historical --manifest "$M" --out "$R"
for seed in 7 17 29; do
    "$P" -B code/probe.py --manifest "$M" --embeddings "$R/embeddings-historical.npz" \
        --historical --lock evidence/development-final/configs.json --seed "$seed" --out "evidence/historical-$seed"
    "$P" -B code/verify_scores.py "evidence/historical-$seed" "$M"
done
"$P" -B code/rollout_baselines.py --manifest "$M" --historical \
    --lock evidence/rollout-development/configs.json --out evidence/rollout-historical

"$P" -B code/native_baseline.py fit --source "$S" --manifest "$M" \
    --representation "$R/representation-best.pt" --out evidence/native-baseline --steps 300
for split in development historical; do
    "$P" -B code/native_baseline.py "$split" --source "$S" --manifest "$M" --out evidence/native-baseline
done
