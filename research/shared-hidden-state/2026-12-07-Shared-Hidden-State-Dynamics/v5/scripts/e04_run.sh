#!/usr/bin/env bash
set -euo pipefail
cd "${1:?E04 remote directory required}"
py="${PYTHON_BIN:-/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() { "$py" -u code/e04_train.py --data data --out "results/$1" "${@:2}"; }
if [[ "${2:-all}" == all ]]; then
    run smoke --steps 12 --schedule-steps 100 --steps-per-eval 6 --batch 256 --smoke
    run smoke --steps 24 --schedule-steps 100 --steps-per-eval 6 --batch 256 --smoke --resume
    run smoke_continuous --steps 24 --schedule-steps 100 --steps-per-eval 6 --batch 256 --smoke
    "$py" code/e04_verify.py --root "$PWD"
    run a2-full-s19 --steps 1000 --schedule-steps 5000 --seed 19
    run a2-full-s19 --steps 5000 --schedule-steps 5000 --seed 19 --resume
fi
for seed in 19 37 73; do
    if [[ "$seed" != 19 ]]; then
        run "a2-full-s${seed}" --steps 5000 --seed "$seed"
    fi
    for cap in 100000 300000; do
        run "a2-${cap}-s${seed}" --steps 5000 --seed "$seed" --train-cap "$cap"
    done
    for arm in dense vae jepa; do
        run "${arm}-full-s${seed}" --mode "$arm" --steps 5000 --seed "$seed"
    done
done
run a2-full-opt20k-s19 --steps 20000 --schedule-steps 20000 --seed 19 --steps-per-eval 1000
