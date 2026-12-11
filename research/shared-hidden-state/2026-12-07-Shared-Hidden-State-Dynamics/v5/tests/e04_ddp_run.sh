set -euo pipefail
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
common=(code/e04_train_ddp_check.py --data data --train-cap 512 --validation-cells 64 --batch 64 --width 32 --latent 8 --depth 1 --schedule-steps 24)
for mode in ae jepa; do
    "$PY" -m torch.distributed.run --standalone --nproc-per-node 2 "${common[@]}" --mode "$mode" --cpu-check --out "ddp_check/${mode}_full" --steps 24
    "$PY" -m torch.distributed.run --standalone --nproc-per-node 2 "${common[@]}" --mode "$mode" --cpu-check --out "ddp_check/${mode}_resume" --steps 12
    "$PY" -m torch.distributed.run --standalone --nproc-per-node 2 "${common[@]}" --mode "$mode" --cpu-check --out "ddp_check/${mode}_resume" --steps 24 --resume
done
"$PY" "${common[@]}" --out ddp_check/cuda --steps 24
"$PY" code/e04_train.py "${common[@]:1}" --out ddp_check/cuda_original --steps 24
"$PY" ddp_check/verify.py
