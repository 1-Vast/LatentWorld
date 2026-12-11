set -eu
python=$1
run=$2
common=(--device cuda --precision bf16 --steps 6 --batch 4 --cap 24 --eval-every 3 --seed 7 --flow-steps 4)
data="$run/benchmark_gpu/data"
mkdir -p "$run/mixed_precision"
"$python" main.py pretrain --small --data "$data/static.npz" --out "$run/mixed_precision/representation.pt" "${common[@]}"
"$python" main.py fit --data "$data/endpoint.npz" --parent "$run/mixed_precision/representation.pt" --out "$run/mixed_precision/endpoint.pt" "${common[@]}"
"$python" main.py evaluate --data "$data/endpoint.npz" --checkpoint "$run/mixed_precision/endpoint.pt" --out "$run/evidence/mixed_precision_evaluation.json" --device cuda --cap 24 --draws 24 --steps 6 --seed 7
"$python" main.py predict --query "$data/query.npz" --checkpoint "$run/mixed_precision/endpoint.pt" --out "$run/mixed_precision/predictions.npz" --device cuda --draws 24 --steps 6 --seed 7
