set -u
project=/root/autodl-tmp
run=$(cd "$(dirname "$0")" && pwd)
out=$run/evidence
mkdir -p "$out"
cd "$project" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$project"
python=/root/miniconda3/bin/python
case "${LCW_PYTHON:-}" in /*) python=$LCW_PYTHON ;; esac
record() {
    local name=$1
    shift
    { date -Iseconds; printf '%q ' "$@"; printf '\n'; "$@"; } >"$out/$name.log" 2>&1
    local result=$?
    printf '%s\t%s\t%s\n' "$name" "$result" "$(date -Iseconds)" >>"$out/status.tsv"
    return "$result"
}
record source_hashes sha256sum -c "$run/local.sha256"
record environment "$python" "$run/environment.py" "$project" "$out"
record tests "$python" -m pytest -q -ra -p no:cacheprovider &
tests=$!
record architecture "$python" -m validation.architecture_check --out "$out/architecture.json" &
architecture=$!
record benchmark_cpu "$python" -m validation.benchmark --out "$run/benchmark_cpu" --device cpu &
cpu=$!
record spatial "$python" -m validation.spatial_benchmark --out "$run/spatial" --seeds 7 17 29 &
spatial=$!
record benchmark_gpu "$python" -m validation.benchmark --out "$run/benchmark_gpu" --device cuda
record mixed_precision bash "$run/mixed_precision.sh" "$python" "$run"
wait "$tests" "$architecture" "$cpu" "$spatial"
find "$run/benchmark_cpu" "$run/benchmark_gpu" "$run/spatial" -type f -name '*.json' -printf '%P\n' 2>/dev/null | sort > "$out/json_path_inventory.txt"
find "$run/benchmark_cpu" "$run/benchmark_gpu" "$run/spatial" -type f \( -name '*.pt' -o -name '*.npz' \) -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum > "$out/remote_checkpoints_and_inputs.sha256"
: > "$run/done"
