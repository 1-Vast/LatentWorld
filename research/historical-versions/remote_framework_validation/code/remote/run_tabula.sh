set -eux
here=$(cd "$(dirname "$0")" && pwd)
base=$(dirname "$here")
project=/root/autodl-tmp
source="$project/datatset/CELLxGENE Census/Tabula_Sapiens 2.0 _All Cells.h5ad"
out="$here/tabula"
mkdir -p "$out"
python=${LCW_PYTHON:-"$base/legacy_diagnostic/diagnostic_venv/bin/python"}
cd "$project"
export PYTHONPATH="$project" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$python" "$here/tabula_prepare.py" "$source" "$out"
launch=("$python")
if [[ -z ${LCW_PYTHON:-} ]]; then launch+=("$base/legacy_diagnostic/legacy_torch.py"); fi
"${launch[@]}" main.py audit --kind static --data "$out/tabula_static.npz" > "$out/tabula_audit.json"
"${launch[@]}" main.py pretrain --data "$out/tabula_static.npz" --out "$out/tabula_representation.pt" --preset small --steps 200 --batch 4 --cap 32 --eval-every 50 --device cuda --seed 7 --lr .0003 --spatial-mode off > "$out/tabula_train.json"
"$python" "$here/tabula_score.py" "$out"
sha256sum "$out/tabula_static.npz" "$out/tabula_representation.pt" "$out/tabula_manifest.json" "$out/tabula_test.json" > "$out/tabula_outputs.sha256"
: > "$out/done"
