#!/usr/bin/env bash
set -euo pipefail
cd "${1:?E04 remote directory required}"
py="${PYTHON_BIN:-/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for source in aida hbca_ar; do
    while ! test -s "data_${source}/manifest.json"; do
        if grep -q Traceback "logs/prepare_${source}.log"; then
            tail -30 "logs/prepare_${source}.log"
            exit 1
        fi
        sleep 5
    done
done
if ! test -s data_mix_adult/manifest.json; then
    "$py" -u code/e04_merge.py --data data data_aida data_hbca_ar --out data_mix_adult
fi
for seed in 19 37 73; do
    "$py" -u code/e04_train.py --data data_mix_adult --out "results/a2-adultmix-818188-s${seed}" --train-cap 818188 --steps 5000 --seed "$seed"
    "$py" -u code/e04_train.py --data data_mix_adult --out "results/a2-adultmix-full-s${seed}" --steps 10000 --schedule-steps 10000 --seed "$seed"
    "$py" -u code/e04_train.py --data data --out "results/a2-tabula-10k-s${seed}" --steps 10000 --schedule-steps 10000 --seed "$seed"
done
